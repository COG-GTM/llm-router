import logging

import httpx

from .config import upstream_urls

logger = logging.getLogger("llm-router.upstream")


class UpstreamPool:
    def __init__(self, urls: list[str] | None = None,
                 transport: httpx.AsyncBaseTransport | None = None,
                 timeout: float = 2.0):
        self._in_flight = {url: 0 for url in (urls or upstream_urls())}
        self._client = httpx.AsyncClient(timeout=timeout, transport=transport)
        self._cache: dict[tuple[str, int], tuple[int, dict]] = {}
        self.timeouts = 0

    async def forward(self, payload: dict) -> tuple[int, dict]:
        key = (payload["prompt"], payload["max_tokens"])
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        url = self._pick()
        try:
            result = await self._post(url, payload)
        except httpx.TimeoutException:
            self.timeouts += 1
            retry_url = self._pick(exclude=url)
            logger.warning("upstream timeout url=%s total_timeouts=%d retrying url=%s",
                           url, self.timeouts, retry_url)
            try:
                result = await self._post(retry_url, payload)
            except httpx.TimeoutException:
                self.timeouts += 1
                logger.warning("upstream timeout on retry url=%s total_timeouts=%d",
                               retry_url, self.timeouts)
                raise

        if result[0] == 200:
            self._cache[key] = result
        return result

    def _pick(self, exclude: str | None = None) -> str:
        candidates = [u for u in self._in_flight if u != exclude] or list(self._in_flight)
        return min(candidates, key=self._in_flight.__getitem__)

    async def _post(self, url: str, payload: dict) -> tuple[int, dict]:
        self._in_flight[url] += 1
        try:
            resp = await self._client.post(f"{url}/v1/completions", json=payload)
            return resp.status_code, resp.json()
        finally:
            self._in_flight[url] -= 1

    async def aclose(self) -> None:
        await self._client.aclose()
