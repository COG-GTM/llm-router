import asyncio

import httpx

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


def test_round_robin_and_passthrough():
    hits: list[str] = []
    urls = ["http://u1:9000", "http://u2:9000", "http://u3:9000"]
    pool = UpstreamPool(urls=urls, transport=_recording_transport(hits))

    async def run():
        results = [await pool.forward({"prompt": "p"}) for _ in range(4)]
        await pool.aclose()
        return results

    results = asyncio.run(run())
    assert hits == ["http://u1:9000", "http://u2:9000", "http://u3:9000", "http://u1:9000"]
    assert all(r == (200, {"completion": "ok"}) for r in results)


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


def test_primary_stays_round_robin_when_every_request_hedges():
    hits: list[str] = []
    pool = UpstreamPool(urls=["http://u1:9000", "http://u2:9000"],
                        transport=_fleet({"u1": 0.03, "u2": 0.03}, hits), hedge_delay=0.005)
    _forward(pool, n=4)
    assert hits[::2] == ["u1", "u2", "u1", "u2"]
    assert hits[1::2] == ["u2", "u1", "u2", "u1"]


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
