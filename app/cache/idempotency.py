from __future__ import annotations

import hashlib
import json
from typing import Any

from fastapi import HTTPException

from app.cache.redis_client import get_redis_text
from app.config import get_settings
from app.core.observability import get_logger

logger = get_logger(__name__)

IDEMPOTENCY_PREFIX = "mf:idempotency:"


def compute_payload_hash(thread_id: str, message: str) -> str:
    """Create a deterministic SHA-256 fingerprint of the request payload."""
    raw = json.dumps({"thread_id": thread_id, "message": message}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def check_or_acquire_idempotency(
    idempotency_key: str,
    payload_hash: str,
) -> dict[str, Any] | None:
    """Check if an Idempotency-Key already exists or atomically acquire it via SET NX.

    Returns:
        - Stored response dict if this key already completed with the same payload.
        - None if we acquired the lock and should execute the request now.
    Raises:
        - HTTPException(409) if the key is currently in_progress or reused with a different payload.
    """
    settings = get_settings()
    client = get_redis_text()
    redis_key = f"{IDEMPOTENCY_PREFIX}{idempotency_key}"

    in_progress_record = json.dumps(
        {"status": "in_progress", "payload_hash": payload_hash}
    )

    # Atomic SET NX EX: only one concurrent caller can win this lock
    acquired = client.set(
        redis_key,
        in_progress_record,
        nx=True,
        ex=settings.idempotency_ttl_seconds,
    )
    if acquired:
        logger.info("idempotency_acquired", idempotency_key=idempotency_key)
        return None

    existing_raw = client.get(redis_key)
    if not existing_raw:
        # Rare race where key expired between SET NX and GET; re-acquire once
        if client.set(redis_key, in_progress_record, nx=True, ex=settings.idempotency_ttl_seconds):
            return None
        raise HTTPException(status_code=409, detail="Concurrent request with same Idempotency-Key.")

    existing = json.loads(existing_raw)
    if existing.get("payload_hash") != payload_hash:
        logger.warning("idempotency_payload_mismatch", idempotency_key=idempotency_key)
        raise HTTPException(
            status_code=409,
            detail="Idempotency-Key cannot be reused with a different request payload.",
        )

    if existing.get("status") == "in_progress":
        raise HTTPException(
            status_code=409,
            detail="A request with this Idempotency-Key is currently in progress.",
        )

    logger.info("idempotency_replay", idempotency_key=idempotency_key)
    return existing.get("response")


def save_idempotency_result(
    idempotency_key: str,
    payload_hash: str,
    response_data: dict[str, Any],
) -> None:
    """Persist the completed response in Redis with TTL so retries replay cleanly."""
    settings = get_settings()
    client = get_redis_text()
    redis_key = f"{IDEMPOTENCY_PREFIX}{idempotency_key}"
    record = json.dumps(
        {
            "status": "completed",
            "payload_hash": payload_hash,
            "response": response_data,
        },
        ensure_ascii=False,
    )
    client.set(redis_key, record, ex=settings.idempotency_ttl_seconds)


def release_idempotency_lock(idempotency_key: str) -> None:
    """Delete an in-progress idempotency lock if execution fails so clients can retry."""
    client = get_redis_text()
    client.delete(f"{IDEMPOTENCY_PREFIX}{idempotency_key}")
