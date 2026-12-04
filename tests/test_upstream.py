import asyncio

import httpx
import pytest

from app.config import upstream_urls
from app.upstream import UpstreamPool


def test_upstream_urls_default(monkeypatch):
    monkeypatch.delenv("LLM_SERVICE_URLS", raising=False)
    assert upstream_urls() == [
        "http://localhost:9001",
        "http://localhost:9002",
        "http://localhost:9003",
    ]


def test_upstream_urls_env(monkeypatch):
    monkeypatch.setenv("LLM_SERVICE_URLS", "http://a:1, http://b:2")
    assert upstream_urls() == ["http://a:1", "http://b:2"]


def _recording_transport(hits: list[str]) -> httpx.MockTransport:
    async def handler(request: httpx.Request) -> httpx.Response:
        hits.append(f"{request.url.scheme}://{request.url.host}:{request.url.port}")
        return httpx.Response(200, json={"completion": "ok"})

    return httpx.MockTransport(handler)


def test_unsampled_replicas_each_get_tried_and_passthrough():
    hits: list[str] = []
    urls = ["http://u1:9000", "http://u2:9000", "http://u3:9000"]
    pool = UpstreamPool(urls=urls, transport=_recording_transport(hits))

    async def run():
        results = [await pool.forward({"prompt": "p"}) for _ in range(3)]
        await pool.aclose()
        return results

    results = asyncio.run(run())
    assert hits == urls
    assert all(r == (200, {"completion": "ok"}) for r in results)


class _FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _timed_transport(hits: list[str], clock: _FakeClock, latency_for) -> httpx.MockTransport:
    """Each request advances the fake clock by `latency_for(host, n)` seconds."""

    async def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request.url.host)
        clock.now += latency_for(request.url.host, len(hits))
        return httpx.Response(200, json={"completion": "ok"})

    return httpx.MockTransport(handler)


def _run_sequential(pool: UpstreamPool, n: int) -> None:
    async def run():
        for _ in range(n):
            await pool.forward({"prompt": "p"})
        await pool.aclose()

    asyncio.run(run())


def test_consistently_slow_replica_is_avoided():
    hits: list[str] = []
    clock = _FakeClock()
    latency = {"fast1": 0.125, "fast2": 0.125, "slow": 1.25}
    pool = UpstreamPool(
        urls=["http://fast1:9000", "http://slow:9000", "http://fast2:9000"],
        transport=_timed_transport(hits, clock, lambda host, n: latency[host]),
        clock=clock, probe_interval=1e9,
    )
    _run_sequential(pool, 60)

    assert hits.count("slow") == 1
    assert abs(hits.count("fast1") - hits.count("fast2")) <= 1


def test_occasional_slow_requests_do_not_evict_a_replica():
    hits: list[str] = []
    clock = _FakeClock()
    pool = UpstreamPool(
        urls=["http://a:9000", "http://b:9000"],
        # every 10th request is a 3 s outlier, whichever replica serves it
        transport=_timed_transport(hits, clock, lambda host, n: 3.0 if n % 10 == 0 else 0.125),
        clock=clock, probe_interval=1e9,
    )
    _run_sequential(pool, 200)

    assert 80 <= hits.count("a") <= 120


def test_idle_slow_replica_is_probed_and_recovers():
    hits: list[str] = []
    clock = _FakeClock()
    latency = {"a": 0.125, "b": 1.25}
    pool = UpstreamPool(
        urls=["http://a:9000", "http://b:9000"],
        transport=_timed_transport(hits, clock, lambda host, n: latency[host]),
        clock=clock, probe_interval=5.0,
    )

    async def run():
        for _ in range(200):
            await pool.forward({"prompt": "p"})
        degraded = hits.count("b")
        latency["b"] = 0.125
        del hits[:]
        for _ in range(400):
            await pool.forward({"prompt": "p"})
        await pool.aclose()
        return degraded

    degraded = asyncio.run(run())
    # ~30 s of fake time while degraded: first try plus one probe per 5 s
    assert 2 <= degraded <= 6
    # old slow samples age out after 30 s, then traffic is shared again
    assert hits.count("b") >= 80


def test_recovered_replica_is_retried_under_sparse_traffic():
    hits: list[str] = []
    clock = _FakeClock()
    latency = {"a": 0.125, "b": 1.25}
    pool = UpstreamPool(
        urls=["http://a:9000", "http://b:9000"],
        transport=_timed_transport(hits, clock, lambda host, n: latency[host]),
        clock=clock, probe_interval=5.0,
    )

    async def run():
        # every request arrives after all replicas have gone stale
        for _ in range(4):
            await pool.forward({"prompt": "p"})
            clock.now += 6.0
        latency["b"] = 0.125
        del hits[:]
        for _ in range(20):
            await pool.forward({"prompt": "p"})
            clock.now += 6.0
        await pool.aclose()

    asyncio.run(run())
    assert hits.count("b") >= 8


def test_slow_replica_takes_overflow_when_fast_one_is_saturated():
    hits: list[str] = []
    clock = _FakeClock()
    release = asyncio.Event()
    latency = {"fast": 0.125, "slow": 1.25}

    async def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request.url.host)
        if release.is_set():
            clock.now += latency[request.url.host]
        else:
            await release.wait()
        return httpx.Response(200, json={"completion": "ok"})

    pool = UpstreamPool(urls=["http://fast:9000", "http://slow:9000"],
                        transport=httpx.MockTransport(handler), clock=clock,
                        probe_interval=1e9)

    async def run():
        release.set()
        for _ in range(10):
            await pool.forward({"prompt": "p"})
        del hits[:]
        release.clear()
        tasks = [asyncio.create_task(pool.forward({"prompt": "p"})) for _ in range(30)]
        await asyncio.sleep(0.05)
        release.set()
        await asyncio.gather(*tasks)
        await pool.aclose()

    asyncio.run(run())
    # 0.125 s x (in flight + 1) only passes 1.25 s once 9 requests are queued on "fast"
    assert hits[:9] == ["fast"] * 9
    assert 1 <= hits.count("slow") <= 4


def test_failing_replica_is_penalised():
    hits: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request.url.host)
        if request.url.host == "bad":
            return httpx.Response(503, json={"detail": "down"})
        return httpx.Response(200, json={"completion": "ok"})

    pool = UpstreamPool(urls=["http://bad:9000", "http://good:9000"],
                        transport=httpx.MockTransport(handler), probe_interval=1e9)

    async def run():
        results = [await pool.forward({"prompt": "p"}) for _ in range(20)]
        await pool.aclose()
        return results

    results = asyncio.run(run())
    assert results[0] == (503, {"detail": "down"})
    assert hits.count("bad") == 1


def test_malformed_reply_is_penalised():
    hits: list[str] = []
    clock = _FakeClock()

    async def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request.url.host)
        if request.url.host == "bad":
            clock.now += 0.125
            return httpx.Response(200, content=b"not json")
        clock.now += 1.25
        return httpx.Response(200, json={"completion": "ok"})

    pool = UpstreamPool(urls=["http://bad:9000", "http://good:9000"],
                        transport=httpx.MockTransport(handler), clock=clock,
                        probe_interval=1e9)

    async def run():
        with pytest.raises(ValueError):
            await pool.forward({"prompt": "p"})
        for _ in range(19):
            await pool.forward({"prompt": "p"})
        await pool.aclose()

    asyncio.run(run())
    assert hits.count("bad") == 1


def test_unencodable_payload_does_not_penalise_a_replica():
    hits: list[str] = []
    pool = UpstreamPool(urls=["http://u1:9000"], transport=_recording_transport(hits))

    async def run():
        with pytest.raises(UnicodeEncodeError):
            await pool.forward({"prompt": "a\ud800b"})
        await pool.aclose()

    asyncio.run(run())
    assert hits == []
    assert not pool._replicas[0].samples
    assert pool._replicas[0].in_flight == 0
