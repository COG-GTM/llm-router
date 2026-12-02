import asyncio
import logging
import time
from itertools import cycle

import httpx

from . import config

log = logging.getLogger(__name__)


class UpstreamPool:
    """Round-robin client for the backend fleet.

    Every backend call is bounded: httpx connect/read/write/pool timeouts, an
    overall deadline per call, and a cap on in-flight calls that rejects
    excess requests immediately instead of queueing them. Replicas that fail
    to connect or time out are skipped for a cooldown period.
    """

    def __init__(self, urls: list[str] | None = None,
                 transport: httpx.AsyncBaseTransport | None = None,
                 *,
                 timeout: httpx.Timeout | None = None,
                 total_timeout: float | None = None,
                 max_inflight: int | None = None,
                 failure_cooldown: float | None = None):
        self._url_list = list(urls or config.upstream_urls())
        self._urls = cycle(self._url_list)
        self._total_timeout = (config.upstream_total_timeout()
                               if total_timeout is None else total_timeout)
        self._max_inflight = (config.upstream_max_inflight()
                              if max_inflight is None else max_inflight)
        self._failure_cooldown = (config.upstream_failure_cooldown()
                                  if failure_cooldown is None else failure_cooldown)
        self._inflight = 0
        self._down_until: dict[str, float] = {}
        self._client = httpx.AsyncClient(
            timeout=timeout or httpx.Timeout(
                connect=config.upstream_connect_timeout(),
                read=config.upstream_read_timeout(),
                write=config.upstream_write_timeout(),
                pool=config.upstream_pool_timeout(),
            ),
            limits=httpx.Limits(max_connections=max(self._max_inflight, 1)),
            transport=transport,
        )

    def _next_url(self) -> str:
        now = time.monotonic()
        first = None
        for _ in range(len(self._url_list)):
            url = next(self._urls)
            first = first or url
            if self._down_until.get(url, 0.0) <= now:
                return url
        return first

    def _mark_down(self, url: str) -> None:
        if self._failure_cooldown > 0:
            self._down_until[url] = time.monotonic() + self._failure_cooldown

    async def forward(self, payload: dict) -> tuple[int, dict]:
        if self._inflight >= self._max_inflight:
            return 503, {"detail": "router busy, try again later"}
        self._inflight += 1
        try:
            return await self._forward(payload)
        finally:
            self._inflight -= 1

    async def _forward(self, payload: dict) -> tuple[int, dict]:
        deadline = time.monotonic() + self._total_timeout
        attempts = len(self._url_list)
        for attempt in range(attempts):
            url = self._next_url()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return 504, {"detail": "upstream timed out"}
            try:
                async with asyncio.timeout(remaining):
                    resp = await self._client.post(f"{url}/v1/completions", json=payload)
                    return resp.status_code, resp.json()
            except httpx.ConnectError as exc:
                # The request never reached this replica, so trying the next one is safe.
                log.warning("upstream %s unreachable: %s", url, exc)
                self._mark_down(url)
                if attempt + 1 == attempts:
                    return 502, {"detail": "upstream unavailable"}
            except (httpx.TimeoutException, TimeoutError):
                log.warning("upstream %s timed out", url)
                self._mark_down(url)
                return 504, {"detail": "upstream timed out"}
            except (httpx.HTTPError, ValueError) as exc:
                log.warning("upstream %s failed: %s", url, exc)
                return 502, {"detail": "upstream error"}
        return 502, {"detail": "upstream unavailable"}

    async def aclose(self) -> None:
        await self._client.aclose()
