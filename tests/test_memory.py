"""Offline smoke tests for ``src.memory``.

These tests never touch a real Redis server.  They inject a fake async
client through the optional ``client`` parameter, preferring ``fakeredis``
when it is installed and falling back to a minimal in-memory fake otherwise.
"""

import asyncio
import inspect

import pytest

import src.memory as memory

try:
    from fakeredis.aioredis import FakeRedis

    HAVE_FAKEREDIS = True
except Exception:  # pragma: no cover - depends on the environment
    HAVE_FAKEREDIS = False


class InMemoryFakeRedis:
    """Minimal async fake implementing only the commands ``src.memory`` uses."""

    def __init__(self):
        self._lists: dict[str, list] = {}
        self._sets: dict[str, set] = {}
        self._ttls: dict[str, int] = {}

    @staticmethod
    def _index(n: int, size: int) -> int:
        return n if n >= 0 else size + n

    def _slice(self, key: str, start: int, stop: int) -> list:
        lst = self._lists.get(key, [])
        size = len(lst)
        if size == 0:
            return []
        s = self._index(start, size)
        e = self._index(stop, size)
        if s < 0:
            s = 0
        if e >= size:
            e = size - 1
        if s > e:
            return []
        return lst[s : e + 1]

    async def rpush(self, key: str, value: str) -> None:
        self._lists.setdefault(key, []).append(value)

    async def ltrim(self, key: str, start: int, stop: int) -> None:
        if key in self._lists:
            self._lists[key] = self._slice(key, start, stop)

    async def lrange(self, key: str, start: int, stop: int) -> list:
        return self._slice(key, start, stop)

    async def expire(self, key: str, seconds: int) -> None:
        self._ttls[key] = seconds

    async def sadd(self, key: str, value: str) -> None:
        self._sets.setdefault(key, set()).add(value)

    async def smembers(self, key: str) -> set:
        return self._sets.get(key, set())


def _new_fake_client():
    if HAVE_FAKEREDIS:
        return FakeRedis(decode_responses=True)
    return InMemoryFakeRedis()


async def _resolve(client):
    # fakeredis versions have differed on whether FakeRedis() returns the
    # client directly or an awaitable; accept both.
    if inspect.isawaitable(client):
        client = await client
    return client


def _run(coro_factory):
    async def scenario():
        client = await _resolve(_new_fake_client())
        return await coro_factory(client)

    return asyncio.run(scenario())


def test_save_turn_then_get_history_ordered_and_limited():
    async def scenario(client):
        await memory.save_turn("s1", "user", "first", client=client)
        await memory.save_turn("s1", "assistant", "second", client=client)
        await memory.save_turn("s1", "user", "third", client=client)

        history = await memory.get_history("s1", 2, client=client)
        assert history == [
            {"role": "assistant", "content": "second"},
            {"role": "user", "content": "third"},
        ]

        full = await memory.get_history("s1", 10, client=client)
        assert full == [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "second"},
            {"role": "user", "content": "third"},
        ]

    _run(scenario)


def test_get_history_returns_oldest_to_newest():
    async def scenario(client):
        await memory.save_turn("s2", "user", "a", client=client)
        await memory.save_turn("s2", "assistant", "b", client=client)
        await memory.save_turn("s2", "user", "c", client=client)

        history = await memory.get_history("s2", 3, client=client)
        assert [item["content"] for item in history] == ["a", "b", "c"]

    _run(scenario)


def test_save_turn_respects_history_limit(monkeypatch):
    monkeypatch.setattr(memory, "REDIS_HISTORY_LIMIT", 2)

    async def scenario(client):
        await memory.save_turn("s3", "user", "one", client=client)
        await memory.save_turn("s3", "assistant", "two", client=client)
        await memory.save_turn("s3", "user", "three", client=client)

        history = await memory.get_history("s3", 10, client=client)
        assert [item["content"] for item in history] == ["two", "three"]

    _run(scenario)


def test_save_fact_then_recall_facts():
    async def scenario(client):
        await memory.save_fact("u1", "user prefers concise answers", client=client)
        await memory.save_fact("u1", "user is an admission officer", client=client)

        facts = await memory.recall_facts("u1", client=client)
        assert facts == [
            "user is an admission officer",
            "user prefers concise answers",
        ]

    _run(scenario)


def test_save_fact_then_recall_facts_single():
    async def scenario(client):
        await memory.save_fact("u2", "fact one", client=client)

        facts = await memory.recall_facts("u2", client=client)
        assert facts == ["fact one"]

    _run(scenario)
