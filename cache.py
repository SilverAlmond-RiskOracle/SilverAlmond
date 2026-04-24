"""
cache.py — Shared cache with Redis backend and in-memory fallback.

Production: set REDIS_URL (e.g., redis://redis:6379/0) for cross-worker
cache sharing. All uvicorn workers read/write the same Redis instance,
eliminating redundant simulations.

Development: if REDIS_URL is unset or Redis is unreachable, falls back
to a per-process in-memory dict (same behaviour as before).

Usage:
    from cache import cache_get, cache_set

    cached = cache_get(key)
    if cached:
        return cached
    result = expensive_computation()
    cache_set(key, result)
"""

import hashlib
import json
import logging
import os
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)

CACHE_TTL = int(os.getenv("SILVER_ALMOND_CACHE_TTL", "60"))
_REDIS_URL = os.getenv("REDIS_URL", "")

# ── Redis client (optional) ──────────────────────────────────────────────────

_redis_client = None

if _REDIS_URL:
    try:
        import redis

        _redis_client = redis.Redis.from_url(_REDIS_URL, decode_responses=True)
        _redis_client.ping()
        logger.info("Redis cache connected: %s", _REDIS_URL)
    except Exception as exc:
        logger.warning("Redis unavailable (%s), falling back to in-memory cache: %s", _REDIS_URL, exc)
        _redis_client = None

# ── In-memory fallback ───────────────────────────────────────────────────────

_cache: dict = {}
_cache_lock = threading.Lock()


# ── Public API ───────────────────────────────────────────────────────────────


def cache_key(payload: dict) -> str:
    """Compute SHA-256 cache key from a dict."""
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def cache_get(key: str) -> Optional[dict]:
    """Retrieve a cached result by key. Returns None on miss."""
    if _redis_client is not None:
        try:
            raw = _redis_client.get(f"sa:{key}")
            if raw:
                return json.loads(str(raw))
        except Exception:
            pass  # Redis error — fall through to in-memory
        return None

    with _cache_lock:
        entry = _cache.get(key)
        if entry and entry[1] > time.monotonic():
            return entry[0]
        _cache.pop(key, None)
    return None


def cache_set(key: str, value: dict) -> None:
    """Store a result in cache with TTL."""
    if CACHE_TTL <= 0:
        return

    if _redis_client is not None:
        try:
            _redis_client.setex(f"sa:{key}", CACHE_TTL, json.dumps(value, default=str))
            return
        except Exception:
            pass  # Redis error — fall through to in-memory

    with _cache_lock:
        _cache[key] = (value, time.monotonic() + CACHE_TTL)
    # Evict expired entries in a separate lock acquisition
    if len(_cache) > 1000:
        now = time.monotonic()
        with _cache_lock:
            expired = [k for k, (_, exp) in _cache.items() if exp <= now]
            for k in expired:
                _cache.pop(k, None)


def cache_entries_live() -> int:
    """Count live (non-expired) entries. For metrics."""
    if _redis_client is not None:
        try:
            result = _redis_client.dbsize()
            return int(result)  # type: ignore[arg-type]
        except Exception:
            return 0
    return sum(1 for _, (_, exp) in _cache.items() if exp > time.monotonic())
