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


def test_passthrough_and_idle_tie_break():
    hits: list[str] = []
    urls = ["http://u1:9000", "http://u2:9000", "http://u3:9000"]
    pool = UpstreamPool(urls=urls, transport=_recording_transport(hits))

    async def run():
        results = [await pool.forward({"prompt": "p"}) for _ in range(3)]
        await pool.aclose()
        return results

    results = asyncio.run(run())
    assert hits == ["http://u1:9000"] * 3
    assert all(r == (200, {"completion": "ok"}) for r in results)
    assert pool._in_flight == {u: 0 for u in urls}


def test_least_in_flight_avoids_busy_upstream():
    hits: list[str] = []
    urls = ["http://u1:9000", "http://u2:9000", "http://u3:9000"]

    async def run():
        release = asyncio.Event()

        async def handler(request: httpx.Request) -> httpx.Response:
            host = f"{request.url.scheme}://{request.url.host}:{request.url.port}"
            hits.append(host)
            if host == "http://u1:9000":
                await release.wait()
            return httpx.Response(200, json={"completion": host})

        pool = UpstreamPool(urls=urls, transport=httpx.MockTransport(handler))
        slow = asyncio.create_task(pool.forward({"prompt": "slow"}))
        await asyncio.sleep(0)
        fast = [await pool.forward({"prompt": "p"}) for _ in range(3)]
        assert pool._in_flight["http://u1:9000"] == 1
        release.set()
        await slow
        await pool.aclose()
        return pool, fast

    pool, fast = asyncio.run(run())
    assert hits[0] == "http://u1:9000"
    assert "http://u1:9000" not in hits[1:]
    assert all(status == 200 for status, _ in fast)
    assert pool._in_flight == {u: 0 for u in urls}


def test_in_flight_released_on_error():
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom", request=request)

    urls = ["http://u1:9000", "http://u2:9000"]
    pool = UpstreamPool(urls=urls, transport=httpx.MockTransport(handler))

    async def run():
        try:
            await pool.forward({"prompt": "p"})
        except httpx.ConnectError:
            pass
        await pool.aclose()

    asyncio.run(run())
    assert pool._in_flight == {u: 0 for u in urls}
