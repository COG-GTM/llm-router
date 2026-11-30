import logging
from itertools import cycle

import httpx

from .config import upstream_urls

logger = logging.getLogger("llm-router.upstream")


class UpstreamPool:
    def __init__(self, urls: list[str] | None = None,
                 transport: httpx.AsyncBaseTransport | None = None,
                 timeout: float = 2.0):
        self._urls = cycle(urls or upstream_urls())
        self._client = httpx.AsyncClient(timeout=timeout, transport=transport)
        self.timeouts = 0

    async def forward(self, payload: dict) -> tuple[int, dict]:
        url = next(self._urls)
        try:
            resp = await self._client.post(f"{url}/v1/completions", json=payload)
        except httpx.TimeoutException:
            self.timeouts += 1
            retry_url = next(self._urls)
            logger.warning("upstream timeout url=%s total_timeouts=%d retrying url=%s",
                           url, self.timeouts, retry_url)
            try:
                resp = await self._client.post(f"{retry_url}/v1/completions", json=payload)
            except httpx.TimeoutException:
                self.timeouts += 1
                logger.warning("upstream timeout on retry url=%s total_timeouts=%d",
                               retry_url, self.timeouts)
                raise
        return resp.status_code, resp.json()

    async def aclose(self) -> None:
        await self._client.aclose()
