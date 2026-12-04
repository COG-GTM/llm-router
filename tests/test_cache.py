import asyncio

import pytest
from fastapi.testclient import TestClient

from app import main
from app.cache import ResponseCache

OK = (200, {"completion": "ok", "signature": "ab" * 32})


class CountingFetch:
    def __init__(self, result=OK, gate: asyncio.Event | None = None):
        self.result = result
        self.gate = gate
        self.calls: list[dict] = []

    async def __call__(self, payload):
        self.calls.append(payload)
        if self.gate is not None:
            await self.gate.wait()
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_repeat_payload_is_served_from_cache():
    cache, fetch = ResponseCache(max_entries=8, ttl_s=60), CountingFetch()

    async def run():
        first = await cache.get_or_fetch({"prompt": "p", "max_tokens": 8}, fetch)
        # key order must not matter
        second = await cache.get_or_fetch({"max_tokens": 8, "prompt": "p"}, fetch)
        return first, second

    first, second = asyncio.run(run())
    assert first == (OK, "miss")
    assert second == (OK, "hit")
    assert len(fetch.calls) == 1
    assert cache.stats()["hit_rate"] == 0.5


def test_different_prompt_or_max_tokens_is_a_different_entry():
    cache, fetch = ResponseCache(max_entries=8, ttl_s=60), CountingFetch()

    async def run():
        await cache.get_or_fetch({"prompt": "p", "max_tokens": 8}, fetch)
        await cache.get_or_fetch({"prompt": "p", "max_tokens": 9}, fetch)
        await cache.get_or_fetch({"prompt": "q", "max_tokens": 8}, fetch)

    asyncio.run(run())
    assert len(fetch.calls) == 3
    assert cache.hits == 0


def test_entries_expire_after_ttl():
    now = [0.0]
    cache = ResponseCache(max_entries=8, ttl_s=10, clock=lambda: now[0])
    fetch = CountingFetch()

    async def run():
        await cache.get_or_fetch({"prompt": "p"}, fetch)
        now[0] = 9.9
        fresh = await cache.get_or_fetch({"prompt": "p"}, fetch)
        now[0] = 10.0
        stale = await cache.get_or_fetch({"prompt": "p"}, fetch)
        return fresh[1], stale[1]

    assert asyncio.run(run()) == ("hit", "miss")
    assert len(fetch.calls) == 2


def test_lru_eviction_bounds_entries_and_keeps_recently_used():
    cache, fetch = ResponseCache(max_entries=2, ttl_s=60), CountingFetch()

    async def run():
        await cache.get_or_fetch({"prompt": "a"}, fetch)
        await cache.get_or_fetch({"prompt": "b"}, fetch)
        await cache.get_or_fetch({"prompt": "a"}, fetch)  # refresh a
        await cache.get_or_fetch({"prompt": "c"}, fetch)  # evicts b
        return [(await cache.get_or_fetch({"prompt": p}, fetch))[1] for p in ("a", "b")]

    assert asyncio.run(run()) == ["hit", "miss"]
    assert cache.stats()["entries"] == 2


def test_non_200_responses_are_not_cached():
    cache = ResponseCache(max_entries=8, ttl_s=60)
    fetch = CountingFetch(result=(503, {"detail": "model overloaded"}))

    async def run():
        return [(await cache.get_or_fetch({"prompt": "p"}, fetch))[1] for _ in range(2)]

    assert asyncio.run(run()) == ["miss", "miss"]
    assert len(fetch.calls) == 2
    assert cache.stats()["entries"] == 0


def test_exceptions_propagate_and_are_not_cached():
    cache = ResponseCache(max_entries=8, ttl_s=60)
    fetch = CountingFetch(result=RuntimeError("connection refused"))

    async def run():
        for _ in range(2):
            with pytest.raises(RuntimeError):
                await cache.get_or_fetch({"prompt": "p"}, fetch)

    asyncio.run(run())
    assert len(fetch.calls) == 2


def test_concurrent_identical_requests_share_one_upstream_call():
    cache = ResponseCache(max_entries=8, ttl_s=60)

    async def run():
        fetch = CountingFetch(gate=asyncio.Event())
        tasks = [asyncio.ensure_future(cache.get_or_fetch({"prompt": "p"}, fetch))
                 for _ in range(5)]
        await asyncio.sleep(0)
        fetch.gate.set()
        return fetch, await asyncio.gather(*tasks)

    fetch, results = asyncio.run(run())
    assert len(fetch.calls) == 1
    assert all(r[0] == OK for r in results)
    assert sorted(r[1] for r in results) == ["coalesced"] * 4 + ["miss"]


def test_cancelled_caller_does_not_cancel_fetch_for_other_waiters():
    cache = ResponseCache(max_entries=8, ttl_s=60)

    async def run():
        fetch = CountingFetch(gate=asyncio.Event())
        leader = asyncio.ensure_future(cache.get_or_fetch({"prompt": "p"}, fetch))
        await asyncio.sleep(0)
        follower = asyncio.ensure_future(cache.get_or_fetch({"prompt": "p"}, fetch))
        await asyncio.sleep(0)
        leader.cancel()
        fetch.gate.set()
        return fetch, await follower, await cache.get_or_fetch({"prompt": "p"}, fetch)

    fetch, follower, later = asyncio.run(run())
    assert follower == (OK, "coalesced")
    assert later == (OK, "hit")
    assert len(fetch.calls) == 1


def test_stalled_fetch_stops_capturing_new_requests():
    now = [0.0]
    cache = ResponseCache(max_entries=8, ttl_s=60, coalesce_max_s=5, clock=lambda: now[0])

    async def run():
        stalled = CountingFetch(gate=asyncio.Event())  # never released
        leader = asyncio.ensure_future(cache.get_or_fetch({"prompt": "p"}, stalled))
        await asyncio.sleep(0)
        now[0] = 5.0
        fresh = CountingFetch()
        retry = await cache.get_or_fetch({"prompt": "p"}, fresh)
        later = await cache.get_or_fetch({"prompt": "p"}, fresh)
        leader.cancel()
        return stalled, fresh, retry, later

    stalled, fresh, retry, later = asyncio.run(run())
    assert retry == (OK, "miss")
    assert later == (OK, "hit")
    assert (len(stalled.calls), len(fresh.calls)) == (1, 1)


def test_max_entries_zero_disables_caching():
    cache, fetch = ResponseCache(max_entries=0, ttl_s=60), CountingFetch()

    async def run():
        return [(await cache.get_or_fetch({"prompt": "p"}, fetch))[1] for _ in range(2)]

    assert asyncio.run(run()) == ["bypass", "bypass"]
    assert len(fetch.calls) == 2


def test_limits_come_from_env(monkeypatch):
    monkeypatch.setenv("LLM_CACHE_MAX_ENTRIES", "7")
    monkeypatch.setenv("LLM_CACHE_TTL_S", "1.5")
    cache = ResponseCache()
    assert (cache.max_entries, cache.ttl_s) == (7, 1.5)


@pytest.mark.parametrize("ttl", ["inf", "nan"])
def test_non_finite_ttl_is_rejected(monkeypatch, ttl):
    monkeypatch.setenv("LLM_CACHE_TTL_S", ttl)
    with pytest.raises(ValueError):
        ResponseCache()


# -- through the API ---------------------------------------------------------


class FakePool:
    def __init__(self, status=200):
        self.status = status
        self.calls: list[dict] = []

    async def forward(self, payload):
        self.calls.append(payload)
        if self.status != 200:
            return self.status, {"detail": "model overloaded"}
        return 200, {"completion": f"answer {len(self.calls)}", "signature": "ab" * 32}

    async def aclose(self):
        pass


def client_with(pool: FakePool) -> TestClient:
    c = TestClient(main.app)
    c.__enter__()
    main.app.state.pool = pool
    return c


def test_generate_repeat_prompt_hits_cache_and_unique_prompt_does_not():
    pool = FakePool()
    c = client_with(pool)
    first = c.post("/v1/generate", json={"prompt": "hot", "max_tokens": 8})
    second = c.post("/v1/generate", json={"prompt": "hot", "max_tokens": 8})
    other = c.post("/v1/generate", json={"prompt": "hot [ctx 1-1]", "max_tokens": 8})
    stats = c.get("/v1/info").json()["cache"]
    c.__exit__(None, None, None)

    assert [r.headers["x-cache"] for r in (first, second, other)] == ["miss", "hit", "miss"]
    assert second.json() == first.json()
    assert len(pool.calls) == 2
    assert (stats["hits"], stats["misses"], stats["entries"]) == (1, 2, 2)


def test_generate_error_is_retried_upstream_on_next_request():
    pool = FakePool(status=503)
    c = client_with(pool)
    statuses = [c.post("/v1/generate", json={"prompt": "hi"}).status_code for _ in range(2)]
    c.__exit__(None, None, None)
    assert statuses == [503, 503]
    assert len(pool.calls) == 2


def test_chat_is_not_cached():
    pool = FakePool()
    c = client_with(pool)
    replies = []
    for _ in range(2):
        cid = c.post("/v1/conversations", json={}).json()["id"]
        resp = c.post("/v1/chat", json={"conversation_id": cid, "message": "hello"})
        replies.append(resp.json()["message"]["content"])
    stats = c.get("/v1/info").json()["cache"]
    c.__exit__(None, None, None)
    assert replies == ["answer 1", "answer 2"]
    assert stats["misses"] == 0
