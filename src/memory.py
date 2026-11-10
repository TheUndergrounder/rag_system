"""
Redis-backed persistent memory for the RAG assistant.

Session dialogue history is stored as a Redis LIST at ``session:{session_id}:history``
where each element is a JSON object ``{"role": ..., "content": ..., "ts": <unix>}``.
Note that ``REDIS_HISTORY_LIMIT`` counts *messages*, not turns: one question plus
its answer is two elements, so the default of 20 keeps about 10 exchanges.
Long-term facts are stored as members of a Redis SET at ``user:{user_id}:facts``
(implemented and tested, but not yet wired into the API).

All public functions are async and default to the shared ``redis.asyncio.Redis``
client returned by :func:`get_client`.  A fake client can be injected through the
optional ``client`` parameter, so tests run without a real Redis server.
"""

from __future__ import annotations

import json
import time
from typing import Optional

from redis.asyncio import Redis

from src.config import (
    REDIS_URL,
    REDIS_SESSION_TTL,
    REDIS_HISTORY_LIMIT,
    REDIS_FACT_TTL,
    REDIS_TIMEOUT,
)

# Shared client, created lazily on first use.
_client: Optional[Redis] = None


def _history_key(session_id: str) -> str:
    return f"session:{session_id}:history"


def _facts_key(user_id: str) -> str:
    return f"user:{user_id}:facts"


def get_client() -> Redis:
    """Return the shared async Redis client, creating it lazily on first call."""
    global _client
    if _client is None:
        _client = Redis.from_url(
            REDIS_URL,
            decode_responses=True,
            # Without these a hung Redis would block the request forever;
            # with them the call fails fast and the API answers memory-less.
            socket_connect_timeout=REDIS_TIMEOUT,
            socket_timeout=REDIS_TIMEOUT,
        )
    return _client


async def close_client() -> None:
    """Close the shared async Redis client, if one exists."""
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


async def ping_memory(client: Optional[Redis] = None) -> bool:
    """Return True when Redis answers PING. Never raises: memory is optional."""
    try:
        pong = await (client or get_client()).ping()
        return bool(pong)
    except Exception:
        return False


async def save_turn(
    session_id: str,
    role: str,
    content: str,
    client: Optional[Redis] = None,
) -> None:
    """Append one dialogue turn to the session history list.

    The list is trimmed to ``REDIS_HISTORY_LIMIT`` newest turns and, when
    ``REDIS_SESSION_TTL`` is greater than zero, its expiry is refreshed.
    """
    client = client or get_client()
    key = _history_key(session_id)
    element = json.dumps(
        {"role": role, "content": content, "ts": time.time()},
        ensure_ascii=False,
    )

    await client.rpush(key, element)

    if REDIS_HISTORY_LIMIT > 0:
        await client.ltrim(key, -REDIS_HISTORY_LIMIT, -1)

    if REDIS_SESSION_TTL > 0:
        await client.expire(key, REDIS_SESSION_TTL)


async def get_history(
    session_id: str,
    limit: int,
    client: Optional[Redis] = None,
) -> list[dict]:
    """Return the last ``limit`` turns, ordered oldest -> newest.

    Each returned dict has the shape ``{"role": ..., "content": ...}``.
    """
    client = client or get_client()
    key = _history_key(session_id)

    if limit <= 0:
        return []

    raw_items = await client.lrange(key, -limit, -1)

    history: list[dict] = []
    for raw in raw_items:
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            # Skip entries that are not valid JSON rather than failing the
            # whole request; the web layer must stay resilient.
            continue
        history.append(
            {"role": parsed.get("role", ""), "content": parsed.get("content", "")}
        )
    return history


async def save_fact(
    user_id: str,
    fact: str,
    client: Optional[Redis] = None,
) -> None:
    """Add one long-term fact to the user's fact set."""
    client = client or get_client()
    key = _facts_key(user_id)

    await client.sadd(key, fact)

    if REDIS_FACT_TTL > 0:
        await client.expire(key, REDIS_FACT_TTL)


async def recall_facts(
    user_id: str,
    client: Optional[Redis] = None,
) -> list[str]:
    """Return all long-term facts stored for a user."""
    client = client or get_client()
    key = _facts_key(user_id)

    members = await client.smembers(key)
    return sorted(members)
