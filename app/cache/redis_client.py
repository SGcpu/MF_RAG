from __future__ import annotations

import redis

from app.config import get_settings

_text_client: redis.Redis | None = None
_binary_client: redis.Redis | None = None


def get_redis_text() -> redis.Redis:
    """Return a shared Redis client decoding keys/values as UTF-8 strings."""
    global _text_client
    if _text_client is None:
        settings = get_settings()
        _text_client = redis.Redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=2.0,
            socket_timeout=2.0,
        )
    return _text_client


def get_redis_binary() -> redis.Redis:
    """Return a shared Redis client returning raw bytes (for float32 vector storage)."""
    global _binary_client
    if _binary_client is None:
        settings = get_settings()
        _binary_client = redis.Redis.from_url(
            settings.redis_url,
            decode_responses=False,
            socket_connect_timeout=2.0,
            socket_timeout=2.0,
        )
    return _binary_client


def close_redis() -> None:
    """Close Redis clients cleanly on application shutdown."""
    global _text_client, _binary_client
    if _text_client is not None:
        _text_client.close()
        _text_client = None
    if _binary_client is not None:
        _binary_client.close()
        _binary_client = None


def check_redis_health() -> dict[str, str]:
    """Ping Redis and return status without crashing if Redis is unreachable."""
    try:
        pong = get_redis_text().ping()
        return {"status": "ok" if pong else "error"}
    except Exception as exc:
        return {"status": "unavailable", "error": str(exc)}
