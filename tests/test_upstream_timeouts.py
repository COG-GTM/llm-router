import asyncio
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from app import main
from app.upstream import UpstreamPool

FAST = httpx.Timeout(connect=0.5, read=0.3, write=0.5, pool=0.5)


def _sleeping_transport(seconds: float) -> httpx.MockTransport:
    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(seconds)
        return httpx.Response(200, json={"completion": "late"})

    return httpx.MockTransport(handler)


def test_client_has_explicit_timeouts_by_default():
    pool = UpstreamPool(urls=["http://u1:9000"])
    t = pool._client.timeout
    assert None not in (t.connect, t.read, t.write, t.pool)
    asyncio.run(pool.aclose())


def test_forward_returns_504_when_backend_is_slower_than_deadline():
    pool = UpstreamPool(urls=["http://u1:9000"], transport=_sleeping_transport(5),
                        timeout=FAST, total_timeout=0.3)

    async def run():
        start = time.monotonic()
        result = await pool.forward({"prompt": "p"})
        await pool.aclose()
        return result, time.monotonic() - start

    (status, body), elapsed = asyncio.run(run())
    assert status == 504
    assert body == {"detail": "upstream timed out"}
    assert elapsed < 1.5


def test_read_timeout_against_backend_that_accepts_but_never_replies():
    async def run():
        async def hang(reader, writer):
            await asyncio.sleep(10)

        server = await asyncio.start_server(hang, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        pool = UpstreamPool(urls=[f"http://127.0.0.1:{port}"], timeout=FAST, total_timeout=10)
        start = time.monotonic()
        result = await pool.forward({"prompt": "p"})
        elapsed = time.monotonic() - start
        await pool.aclose()
        server.close()
        return result, elapsed

    (status, _), elapsed = asyncio.run(run())
    assert status == 504
    assert elapsed < 1.5


def test_request_beyond_concurrency_cap_fails_fast():
    release = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        await release.wait()
        return httpx.Response(200, json={"completion": "ok"})

    pool = UpstreamPool(urls=["http://u1:9000"], transport=httpx.MockTransport(handler),
                        timeout=FAST, total_timeout=5, max_inflight=1)

    async def run():
        first = asyncio.create_task(pool.forward({"prompt": "a"}))
        await asyncio.sleep(0.05)
        start = time.monotonic()
        second = await pool.forward({"prompt": "b"})
        elapsed = time.monotonic() - start
        release.set()
        result = await first
        third = await pool.forward({"prompt": "c"})
        await pool.aclose()
        return result, second, third, elapsed

    first, second, third, elapsed = asyncio.run(run())
    assert first == (200, {"completion": "ok"})
    assert second[0] == 503
    assert elapsed < 0.1
    assert third == (200, {"completion": "ok"})


def test_unreachable_replica_fails_over_and_is_skipped_during_cooldown():
    hits: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request.url.host)
        if request.url.host == "down":
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json={"completion": "ok"})

    pool = UpstreamPool(urls=["http://down:9000", "http://up:9000"],
                        transport=httpx.MockTransport(handler), timeout=FAST,
                        total_timeout=5, failure_cooldown=60)

    async def run():
        results = [await pool.forward({"prompt": "p"}) for _ in range(3)]
        await pool.aclose()
        return results

    results = asyncio.run(run())
    assert all(r == (200, {"completion": "ok"}) for r in results)
    assert hits == ["down", "up", "up", "up"]


def test_all_replicas_unreachable_returns_502():
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    pool = UpstreamPool(urls=["http://a:1", "http://b:1"], transport=httpx.MockTransport(handler),
                        timeout=FAST, total_timeout=5)

    async def run():
        result = await pool.forward({"prompt": "p"})
        await pool.aclose()
        return result

    assert asyncio.run(run()) == (502, {"detail": "upstream unavailable"})


def test_non_json_backend_reply_returns_502():
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text="<html>oops"))
    pool = UpstreamPool(urls=["http://u1:9000"], transport=transport, timeout=FAST, total_timeout=5)

    async def run():
        result = await pool.forward({"prompt": "p"})
        await pool.aclose()
        return result

    assert asyncio.run(run()) == (502, {"detail": "upstream error"})


@pytest.fixture
def slow_client():
    c = TestClient(main.app)
    c.__enter__()
    main.app.state.pool = UpstreamPool(urls=["http://u1:9000"], transport=_sleeping_transport(5),
                                       timeout=FAST, total_timeout=0.3)
    yield c
    c.__exit__(None, None, None)


def test_generate_route_returns_504_within_deadline(slow_client):
    start = time.monotonic()
    r = slow_client.post("/v1/generate", json={"prompt": "hi"})
    assert r.status_code == 504
    assert r.json() == {"detail": "upstream timed out"}
    assert time.monotonic() - start < 1.5


def test_chat_route_returns_504_within_deadline_and_persists_nothing(slow_client):
    cid = slow_client.post("/v1/conversations", json={}).json()["id"]
    start = time.monotonic()
    r = slow_client.post("/v1/chat", json={"conversation_id": cid, "message": "hello"})
    assert r.status_code == 504
    assert r.json()["detail"] == "upstream timed out"
    assert time.monotonic() - start < 1.5
    assert slow_client.get(f"/v1/conversations/{cid}/messages").json() == []


def test_failover_reaches_recovered_replica_while_all_are_cooling_down():
    hits: list[str] = []
    healthy = {"a": False, "b": False}

    async def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request.url.host)
        if not healthy[request.url.host]:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json={"completion": "ok"})

    pool = UpstreamPool(urls=["http://a:1", "http://b:1"], transport=httpx.MockTransport(handler),
                        timeout=FAST, total_timeout=5, failure_cooldown=60)

    async def run():
        first = await pool.forward({"prompt": "p"})
        healthy["b"] = True
        second = await pool.forward({"prompt": "p"})
        await pool.aclose()
        return first, second

    first, second = asyncio.run(run())
    assert first[0] == 502
    assert second == (200, {"completion": "ok"})
    assert hits[:2] == ["a", "b"]
    assert sorted(hits[2:]) in (["b"], ["a", "b"])


def test_non_positive_max_inflight_is_clamped(monkeypatch):
    monkeypatch.setenv("UPSTREAM_MAX_INFLIGHT", "0")
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"completion": "ok"}))
    pool = UpstreamPool(urls=["http://u1:9000"], transport=transport, timeout=FAST, total_timeout=5)

    async def run():
        result = await pool.forward({"prompt": "p"})
        await pool.aclose()
        return result

    assert asyncio.run(run()) == (200, {"completion": "ok"})


def test_failure_logs_redact_url_credentials(caplog):
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    pool = UpstreamPool(urls=["http://user:hunter2@a:1/key-hunter3?token=hunter4"], transport=httpx.MockTransport(handler),
                        timeout=FAST, total_timeout=5)

    async def run():
        result = await pool.forward({"prompt": "p"})
        await pool.aclose()
        return result

    with caplog.at_level("WARNING", logger="app.upstream"):
        assert asyncio.run(run())[0] == 502
    assert "http://a:1" in caplog.text
    assert "hunter" not in caplog.text and "user" not in caplog.text


def test_timeout_does_not_put_replica_in_cooldown():
    hits: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request.url.host)
        if request.content and b"slow" in request.content:
            await asyncio.sleep(5)
        return httpx.Response(200, json={"completion": "ok"})

    pool = UpstreamPool(urls=["http://a:1", "http://b:1"], transport=httpx.MockTransport(handler),
                        timeout=FAST, total_timeout=0.2, failure_cooldown=60)

    async def run():
        slow = await pool.forward({"prompt": "slow"})
        rest = [await pool.forward({"prompt": "p"}) for _ in range(3)]
        await pool.aclose()
        return slow, rest

    slow, rest = asyncio.run(run())
    assert slow[0] == 504
    assert all(r == (200, {"completion": "ok"}) for r in rest)
    assert hits == ["a", "b", "a", "b"]


def test_redact_never_raises():
    from app.upstream import _redact

    assert _redact("http://user:pw@h:1/k?t=s") == "http://h:1"
    assert _redact("http://xn--a.example") in ("<invalid url>", "http://xn--a.example")


def test_duplicate_urls_all_unreachable_returns_502():
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    pool = UpstreamPool(urls=["http://a:1", "http://a:1", "http://b:1"],
                        transport=httpx.MockTransport(handler), timeout=FAST, total_timeout=1)

    async def run():
        try:
            return await pool.forward({"prompt": "p"})
        finally:
            await pool.aclose()

    assert asyncio.run(run()) == (502, {"detail": "upstream unavailable"})


def test_repeated_urls_keep_their_routing_weight():
    hits: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request.url.host)
        return httpx.Response(200, json={"completion": "ok"})

    pool = UpstreamPool(urls=["http://a:1", "http://a:1", "http://b:1"],
                        transport=httpx.MockTransport(handler), timeout=FAST)

    async def run():
        for _ in range(6):
            await pool.forward({"prompt": "p"})
        await pool.aclose()

    asyncio.run(run())
    assert hits == ["a", "a", "b", "a", "a", "b"]


def test_successful_reply_clears_cooldown():
    down = {"a": True, "b": True}
    hits: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request.url.host)
        if down[request.url.host]:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json={"completion": "ok"})

    pool = UpstreamPool(urls=["http://a:1", "http://b:1"], transport=httpx.MockTransport(handler),
                        timeout=FAST, total_timeout=1, failure_cooldown=60)

    async def run():
        assert (await pool.forward({"prompt": "p"}))[0] == 502
        down["b"] = False
        assert (await pool.forward({"prompt": "p"}))[0] == 200
        hits.clear()
        assert (await pool.forward({"prompt": "p"}))[0] == 200
        await pool.aclose()

    asyncio.run(run())
    assert hits == ["b"]


def test_stale_reply_does_not_clear_newer_cooldown():
    release = asyncio.Event()
    calls = {"n": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            await release.wait()
            return httpx.Response(200, json={"completion": "ok"})
        raise httpx.ConnectError("refused", request=request)

    pool = UpstreamPool(urls=["http://a:1"], transport=httpx.MockTransport(handler),
                        timeout=FAST, total_timeout=1, failure_cooldown=60)

    async def run():
        slow = asyncio.create_task(pool.forward({"prompt": "p"}))
        await asyncio.sleep(0.01)
        assert (await pool.forward({"prompt": "p"}))[0] == 502
        release.set()
        assert (await slow)[0] == 200
        down = "http://a:1" in pool._down_until
        await pool.aclose()
        return down

    assert asyncio.run(run())


def test_reply_clears_infinite_cooldown():
    down = {"a": True}

    async def handler(request: httpx.Request) -> httpx.Response:
        if down["a"]:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json={"completion": "ok"})

    pool = UpstreamPool(urls=["http://a:1"], transport=httpx.MockTransport(handler),
                        timeout=FAST, total_timeout=1, failure_cooldown=float("inf"))

    async def run():
        assert (await pool.forward({"prompt": "p"}))[0] == 502
        down["a"] = False
        assert (await pool.forward({"prompt": "p"}))[0] == 200
        cleared = "http://a:1" not in pool._down_until
        await pool.aclose()
        return cleared

    assert asyncio.run(run())


def test_openapi_documents_router_errors():
    paths = main.app.openapi()["paths"]
    for path in ("/v1/generate", "/v1/chat"):
        assert {"502", "503", "504"} <= set(paths[path]["post"]["responses"])


def test_all_cooling_fallback_rotates_between_requests():
    hits: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request.url.host)
        if request.url.host == "a":
            await asyncio.sleep(5)
        return httpx.Response(200, json={"completion": "ok"})

    pool = UpstreamPool(urls=["http://a:1", "http://b:1"], transport=httpx.MockTransport(handler),
                        timeout=FAST, total_timeout=0.2, failure_cooldown=60)
    pool._mark_down("http://a:1")
    pool._mark_down("http://b:1")

    async def run():
        first = await pool.forward({"prompt": "p"})
        second = await pool.forward({"prompt": "p"})
        await pool.aclose()
        return first[0], second[0]

    assert asyncio.run(run()) == (504, 200)
    assert hits == ["a", "b"]
