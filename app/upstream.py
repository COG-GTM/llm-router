from itertools import cycle

import httpx

from .config import upstream_urls


class UpstreamPool:
    def __init__(self, urls: list[str] | None = None,
                 transport: httpx.AsyncBaseTransport | None = None):
        self._urls = cycle(urls or upstream_urls())
        self._client = httpx.AsyncClient(timeout=None, transport=transport)
        self._cache: dict[tuple[str, int], tuple[int, dict]] = {}

    async def forward(self, payload: dict) -> tuple[int, dict]:
        key = (payload["prompt"], payload["max_tokens"])
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        url = next(self._urls)
        resp = await self._client.post(f"{url}/v1/completions", json=payload)
        result = resp.status_code, resp.json()
        if resp.status_code == 200:
            self._cache[key] = result
        return result

    async def aclose(self) -> None:
        await self._client.aclose()
