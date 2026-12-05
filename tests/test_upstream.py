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
                        probe_interval=1e9, max_attempts=1)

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
                        transport=httpx.MockTransport(handler), probe_interval=1e9, max_attempts=1)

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
                        probe_interval=1e9, max_attempts=1)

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


def _fleet(delays: dict[str, float], hits: list[str], statuses: dict[str, int] | None = None,
           cancelled: list[str] | None = None) -> httpx.MockTransport:
    async def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        hits.append(host)
        try:
            await asyncio.sleep(delays.get(host, 0))
        except asyncio.CancelledError:
            if cancelled is not None:
                cancelled.append(host)
            raise
        status = (statuses or {}).get(host, 200)
        return httpx.Response(status, json={"completion": host})

    return httpx.MockTransport(handler)


_URLS = ["http://u1:9000", "http://u2:9000", "http://u3:9000"]


def _forward(pool: UpstreamPool, n: int = 1):
    async def run():
        results = [await pool.forward({"prompt": "p"}) for _ in range(n)]
        await pool.aclose()
        return results

    return asyncio.run(run())


def test_fast_request_is_not_hedged():
    hits: list[str] = []
    pool = UpstreamPool(urls=_URLS, transport=_fleet({}, hits), hedge_delay=0.2)
    assert _forward(pool) == [(200, {"completion": "u1"})]
    assert hits == ["u1"]
    assert pool.stats["hedged_requests"] == 0


def test_slow_request_is_hedged_to_next_replica_and_loser_cancelled():
    hits: list[str] = []
    cancelled: list[str] = []
    pool = UpstreamPool(urls=_URLS, transport=_fleet({"u1": 5}, hits, cancelled=cancelled),
                        hedge_delay=0.02)
    assert _forward(pool) == [(200, {"completion": "u2"})]
    assert hits == ["u1", "u2"]
    assert cancelled == ["u1"]
    assert pool.stats["hedged_requests"] == 1
    assert pool.stats["hedge_wins"] == 1


def test_first_attempt_can_still_win_after_hedge():
    hits: list[str] = []
    pool = UpstreamPool(urls=_URLS, transport=_fleet({"u1": 0.08, "u2": 5}, hits),
                        hedge_delay=0.02, max_attempts=2)
    assert _forward(pool) == [(200, {"completion": "u1"})]
    assert hits == ["u1", "u2"]
    assert pool.stats["hedge_wins"] == 0


def test_second_hedge_goes_to_third_replica():
    hits: list[str] = []
    pool = UpstreamPool(urls=_URLS, transport=_fleet({"u1": 5, "u2": 5}, hits),
                        hedge_delay=0.02)
    assert _forward(pool) == [(200, {"completion": "u3"})]
    assert hits == ["u1", "u2", "u3"]
    assert pool.stats["hedges"] == 2
    assert pool.stats["hedged_requests"] == 1


def test_max_attempts_one_disables_hedging():
    hits: list[str] = []
    pool = UpstreamPool(urls=_URLS, transport=_fleet({"u1": 0.1}, hits),
                        hedge_delay=0.01, max_attempts=1)
    assert _forward(pool) == [(200, {"completion": "u1"})]
    assert hits == ["u1"]


def test_hedge_budget_caps_extra_load():
    hits: list[str] = []
    pool = UpstreamPool(urls=["http://u1:9000", "http://u2:9000"],
                        transport=_fleet({"u1": 0.03, "u2": 0.03}, hits),
                        hedge_delay=0.005, hedge_budget=0)
    results = _forward(pool, n=20)
    assert all(status == 200 for status, _ in results)
    assert pool.stats["hedges"] == 10  # the initial burst, then nothing
    assert pool.stats["budget_denied"] == 10
    assert len(hits) == 30


def test_5xx_fails_over_immediately():
    hits: list[str] = []
    pool = UpstreamPool(urls=_URLS, transport=_fleet({}, hits, statuses={"u1": 503}),
                        hedge_delay=5)
    assert _forward(pool) == [(200, {"completion": "u2"})]
    assert hits == ["u1", "u2"]
    assert pool.stats["failovers"] == 1


def test_4xx_is_passed_through_without_retry():
    hits: list[str] = []
    pool = UpstreamPool(urls=_URLS, transport=_fleet({}, hits, statuses={"u1": 422}),
                        hedge_delay=5)
    assert _forward(pool) == [(422, {"completion": "u1"})]
    assert hits == ["u1"]


def test_last_error_returned_when_every_replica_fails():
    hits: list[str] = []
    statuses = {"u1": 500, "u2": 502, "u3": 503}
    pool = UpstreamPool(urls=_URLS, transport=_fleet({}, hits, statuses=statuses),
                        hedge_delay=5)
    assert _forward(pool) == [(503, {"completion": "u3"})]
    assert hits == ["u1", "u2", "u3"]


def test_transport_error_fails_over_then_raises_if_all_fail():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "u1":
            raise httpx.ConnectError("down")
        return httpx.Response(200, json={"completion": "ok"})

    pool = UpstreamPool(urls=_URLS, transport=httpx.MockTransport(handler), hedge_delay=5)
    assert _forward(pool) == [(200, {"completion": "ok"})]

    def all_down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    pool = UpstreamPool(urls=_URLS, transport=httpx.MockTransport(all_down), hedge_delay=5)
    try:
        _forward(pool)
    except httpx.ConnectError:
        pass
    else:
        raise AssertionError("expected ConnectError")


def test_every_hedged_request_reaches_both_replicas():
    hits: list[str] = []
    pool = UpstreamPool(urls=["http://u1:9000", "http://u2:9000"],
                        transport=_fleet({"u1": 0.03, "u2": 0.03}, hits), hedge_delay=0.005)
    _forward(pool, n=4)
    assert [set(hits[i:i + 2]) for i in range(0, 8, 2)] == [{"u1", "u2"}] * 4


def test_hedge_goes_to_fastest_untried_replica():
    hits: list[str] = []
    delays = {"u1": 0.0, "u2": 0.0, "u3": 0.06}
    pool = UpstreamPool(urls=_URLS, transport=_fleet(delays, hits), hedge_delay=0.02,
                        max_attempts=2, probe_interval=1e9)

    async def run():
        for _ in range(12):
            await pool.forward({"prompt": "p"})
        del hits[:]
        delays["u1"] = delays["u2"] = 0.2
        delays["u3"] = 0.0
        # u3 is remembered as slow, so the primary and the hedge both avoid it
        await pool.forward({"prompt": "p"})
        await pool.aclose()

    asyncio.run(run())
    assert sorted(hits) == ["u1", "u2"]


def test_duplicate_urls_do_not_hang():
    hits: list[str] = []
    pool = UpstreamPool(urls=["http://u1:9000", "http://u1:9000", "http://u2:9000"],
                        transport=_fleet({}, hits, statuses={"u1": 500, "u2": 500}),
                        hedge_delay=5)
    assert _forward(pool)[0][0] == 500
    assert hits == ["u1", "u2"]


def test_failed_hedge_is_replaced_while_primary_still_pending():
    hits: list[str] = []
    pool = UpstreamPool(urls=_URLS, transport=_fleet({"u1": 5}, hits, statuses={"u2": 503}),
                        hedge_delay=0.02)
    assert _forward(pool) == [(200, {"completion": "u3"})]
    assert hits == ["u1", "u2", "u3"]
    assert pool.stats["hedges"] == 1
    assert pool.stats["failovers"] == 1
    assert pool.stats["hedge_wins"] == 0


def test_concurrent_requests_cannot_overspend_budget():
    hits: list[str] = []
    pool = UpstreamPool(urls=["http://u1:9000", "http://u2:9000"],
                        transport=_fleet({"u1": 0.05, "u2": 0.05}, hits),
                        hedge_delay=0.01, hedge_budget=0)

    async def run():
        await asyncio.gather(*(pool.forward({"prompt": "p"}) for _ in range(30)))
        await pool.aclose()

    asyncio.run(run())
    assert pool.stats["hedges"] == 10
    assert len(hits) == 40


def test_failover_spends_budget():
    hits: list[str] = []
    pool = UpstreamPool(urls=["http://u1:9000", "http://u2:9000"],
                        transport=_fleet({}, hits, statuses={"u1": 500, "u2": 500}),
                        hedge_delay=5, hedge_budget=0)
    results = _forward(pool, n=15)
    assert all(status == 500 for status, _ in results)
    assert pool.stats["failovers"] == 10
    assert pool.stats["budget_denied"] == 5
    assert len(hits) == 25


def test_429_from_hedge_does_not_cancel_primary():
    hits: list[str] = []
    pool = UpstreamPool(urls=_URLS, transport=_fleet({"u1": 0.08}, hits, statuses={"u2": 429}),
                        hedge_delay=0.02, max_attempts=2)
    assert _forward(pool) == [(200, {"completion": "u1"})]
    assert hits == ["u1", "u2"]


def test_upstream_error_response_preferred_over_transport_error():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "u1":
            return httpx.Response(503, json={"detail": "overloaded"})
        raise httpx.ConnectError("down")

    pool = UpstreamPool(urls=_URLS, transport=httpx.MockTransport(handler), hedge_delay=5)
    assert _forward(pool) == [(503, {"detail": "overloaded"})]


def test_hedge_resumes_when_budget_refills():
    hits: list[str] = []
    pool = UpstreamPool(urls=_URLS, transport=_fleet({"u1": 5}, hits), hedge_delay=0.02)
    pool._tokens = 0

    async def run():
        slow = asyncio.create_task(pool.forward({"prompt": "p"}))
        await asyncio.sleep(0.03)
        assert hits == ["u1"]
        pool._tokens = 1
        result = await slow
        await pool.aclose()
        return result

    assert asyncio.run(run()) == (200, {"completion": "u2"})
    assert pool.stats["budget_denied"] == 1


def test_replica_that_always_loses_to_its_hedge_is_avoided():
    hits: list[str] = []
    pool = UpstreamPool(urls=["http://u1:9000", "http://u2:9000"],
                        transport=_fleet({"u1": 0.2, "u2": 0.0}, hits), hedge_delay=0.02,
                        probe_interval=1e9)
    _forward(pool, n=12)
    # u1 never answers before it is cancelled, but its cancelled attempts still count as slow
    assert hits[-6:] == ["u2"] * 6
    assert pool.stats["hedges"] <= 3


def test_rate_limited_replica_is_penalised():
    hits: list[str] = []
    pool = UpstreamPool(urls=["http://limited:9000", "http://good:9000"],
                        transport=_fleet({"good": 0.01}, hits, statuses={"limited": 429}),
                        probe_interval=1e9, max_attempts=1)
    results = _forward(pool, n=20)
    assert results[0][0] == 429
    assert hits.count("limited") == 1
