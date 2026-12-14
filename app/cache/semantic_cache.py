from __future__ import annotations

import hashlib
import json
import struct
import time
from typing import Any

import numpy as np
from redis.commands.search.field import TagField, TextField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query

from app.cache.redis_client import get_redis_binary
from app.config import get_settings
from app.core.observability import get_logger, get_tracer
from app.rag.retriever import embed_query

logger = get_logger(__name__)
tracer = get_tracer(__name__)

CACHE_INDEX_NAME = "idx:mf_semantic_cache"
CACHE_KEY_PREFIX = "mf:semcache:"
CACHEABLE_INTENTS = {"sid_rules", "factsheet_data", "hybrid_and_math"}


def _to_float32_bytes(vec: list[float]) -> bytes:
    """Pack a 768-dim float list into compact little-endian float32 bytes for Redis HNSW."""
    return np.asarray(vec, dtype=np.float32).tobytes()


def ensure_semantic_index() -> None:
    """Create the RediSearch HNSW vector index on mf:semcache:* hashes if missing."""
    settings = get_settings()
    client = get_redis_binary()
    try:
        client.ft(CACHE_INDEX_NAME).info()
        return
    except Exception:
        pass

    schema = (
        TextField("sanitized_query"),
        TagField("intent"),
        TextField("response_json"),
        VectorField(
            "embedding",
            "HNSW",
            {
                "TYPE": "FLOAT32",
                "DIM": settings.embedding_dim,
                "DISTANCE_METRIC": "COSINE",
                "M": 16,
                "EF_CONSTRUCTION": 64,
            },
        ),
    )
    definition = IndexDefinition(prefix=[CACHE_KEY_PREFIX], index_type=IndexType.HASH)
    client.ft(CACHE_INDEX_NAME).create_index(fields=schema, definition=definition)
    logger.info("redis_semantic_index_created", index_name=CACHE_INDEX_NAME, dim=settings.embedding_dim)


def lookup_semantic_cache(sanitized_query: str) -> tuple[dict[str, Any] | None, list[float] | None, float]:
    """Search Redis HNSW for a semantically equivalent cached answer.

    Returns:
        (cached_response_dict_or_None, query_embedding, top_cosine_similarity)
    """
    settings = get_settings()
    with tracer.start_as_current_span("redis_semantic_cache_lookup") as span:
        t0 = time.perf_counter()
        try:
            ensure_semantic_index()
            query_vec = embed_query(sanitized_query)
            vec_bytes = _to_float32_bytes(query_vec)

            q = (
                Query("*=>[KNN 1 @embedding $vec AS vector_distance]")
                .sort_by("vector_distance")
                .return_fields("sanitized_query", "intent", "response_json", "vector_distance")
                .paging(0, 1)
                .dialect(2)
            )
            client = get_redis_binary()
            res = client.ft(CACHE_INDEX_NAME).search(q, query_params={"vec": vec_bytes})

            duration_ms = round((time.perf_counter() - t0) * 1000, 2)
            if not res.docs:
                span.set_attribute("cache.hit", False)
                logger.info("semantic_cache_miss", reason="empty_index", duration_ms=duration_ms)
                return None, query_vec, 0.0

            doc = res.docs[0]
            # Redis COSINE distance = 1 - cosine_similarity
            distance = float(doc.vector_distance)
            similarity = round(1.0 - distance, 4)
            span.set_attribute("cache.similarity", similarity)

            if similarity >= settings.semantic_cache_threshold:
                raw_json = doc.response_json
                if isinstance(raw_json, bytes):
                    raw_json = raw_json.decode("utf-8")
                payload = json.loads(raw_json)
                span.set_attribute("cache.hit", True)
                logger.info(
                    "semantic_cache_hit",
                    similarity=similarity,
                    threshold=settings.semantic_cache_threshold,
                    duration_ms=duration_ms,
                )
                return payload, query_vec, similarity

            span.set_attribute("cache.hit", False)
            logger.info(
                "semantic_cache_miss",
                similarity=similarity,
                threshold=settings.semantic_cache_threshold,
                duration_ms=duration_ms,
            )
            return None, query_vec, similarity
        except Exception as exc:
            logger.warning("semantic_cache_lookup_error", error=str(exc))
            return None, None, 0.0


def store_semantic_cache(
    sanitized_query: str,
    query_vec: list[float] | None,
    intent: str,
    verification_passed: bool,
    response_data: dict[str, Any],
) -> bool:
    """Store a verified, non-advisory response in Redis with nightly TTL expiration."""
    if not verification_passed or intent not in CACHEABLE_INTENTS:
        return False

    settings = get_settings()
    try:
        ensure_semantic_index()
        vec = query_vec if query_vec is not None else embed_query(sanitized_query)
        key_hash = hashlib.sha256(sanitized_query.encode("utf-8")).hexdigest()[:24]
        redis_key = f"{CACHE_KEY_PREFIX}{key_hash}"

        client = get_redis_binary()
        pipe = client.pipeline()
        pipe.hset(
            redis_key,
            mapping={
                "sanitized_query": sanitized_query.encode("utf-8"),
                "intent": intent.encode("utf-8"),
                "response_json": json.dumps(response_data, ensure_ascii=False).encode("utf-8"),
                "embedding": _to_float32_bytes(vec),
            },
        )
        pipe.expire(redis_key, settings.semantic_cache_ttl_seconds)
        pipe.execute()

        logger.info(
            "semantic_cache_stored",
            redis_key=redis_key,
            intent=intent,
            ttl_seconds=settings.semantic_cache_ttl_seconds,
        )
        return True
    except Exception as exc:
        logger.warning("semantic_cache_store_error", error=str(exc))
        return False
