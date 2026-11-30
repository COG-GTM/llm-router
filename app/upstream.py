import httpx

from .config import upstream_urls


class UpstreamPool:
    def __init__(self, urls: list[str] | None = None,
                 transport: httpx.AsyncBaseTransport | None = None):
        self._in_flight = {url: 0 for url in (urls or upstream_urls())}
        self._client = httpx.AsyncClient(timeout=None, transport=transport)

    async def forward(self, payload: dict) -> tuple[int, dict]:
        url = min(self._in_flight, key=self._in_flight.__getitem__)
        self._in_flight[url] += 1
        try:
            resp = await self._client.post(f"{url}/v1/completions", json=payload)
            return resp.status_code, resp.json()
        finally:
            self._in_flight[url] -= 1

    async def aclose(self) -> None:
        await self._client.aclose()
