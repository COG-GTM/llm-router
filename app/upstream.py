import asyncio
import logging
import time
from itertools import cycle

import httpx

from . import config

log = logging.getLogger(__name__)


def _redact(url: str) -> str:
    """Scheme, host and port only: userinfo, path and query may carry credentials."""
    try:
        parsed = httpx.URL(url)
        port = f":{parsed.port}" if parsed.port else ""
        return f"{parsed.scheme}://{parsed.host}{port}"
    except Exception:
        return "<invalid url>"


UPSTREAM_ERROR_RESPONSES = {
    502: {"description": "Upstream unavailable or returned an invalid reply"},
    503: {"description": "Router busy (too many backend calls in flight), or a backend's own 503 passed through"},
    504: {"description": "Upstream timed out"},
}


class UpstreamPool:
    """Round-robin client for the backend fleet.

    Every backend call is bounded: httpx connect/read/write/pool timeouts, an
    overall deadline per call, and a cap on in-flight calls that rejects
    excess requests immediately instead of queueing them. Replicas that
    can't be connected to are skipped for a cooldown period.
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
        self._max_inflight = max(1, config.upstream_max_inflight()
                                 if max_inflight is None else max_inflight)
        self._failure_cooldown = (config.upstream_failure_cooldown()
                                  if failure_cooldown is None else failure_cooldown)
        self._inflight = 0
        self._down_until: dict[str, float] = {}
        self._down_at: dict[str, float] = {}
        self._client = httpx.AsyncClient(
            timeout=timeout or httpx.Timeout(
                connect=config.upstream_connect_timeout(),
                read=config.upstream_read_timeout(),
                write=config.upstream_write_timeout(),
                pool=config.upstream_pool_timeout(),
            ),
            limits=httpx.Limits(max_connections=self._max_inflight),
            transport=transport,
        )

    def _next_url(self, exclude: set[str]) -> str:
        now = time.monotonic()
        fallback = None
        for _ in range(len(self._url_list)):
            url = next(self._urls)
            if url in exclude:
                continue
            if self._down_until.get(url, 0.0) <= now:
                return url
            fallback = fallback or url
        # A full scan leaves the cursor where it started; step past it so the
        # next all-cooling request falls back to a different replica.
        next(self._urls)
        return fallback

    def _mark_down(self, url: str) -> None:
        if self._failure_cooldown > 0:
            now = time.monotonic()
            self._down_at[url] = now
            self._down_until[url] = now + self._failure_cooldown

    def _clear_down(self, url: str, since: float) -> None:
        # A reply only proves recovery if the replica was marked down before this request began.
        marked = self._down_at.get(url)
        if marked is not None and marked <= since:
            del self._down_at[url]
            self._down_until.pop(url, None)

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
        attempts = len(set(self._url_list))
        tried: set[str] = set()
        for attempt in range(attempts):
            url = self._next_url(tried)
            tried.add(url)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return 504, {"detail": "upstream timed out"}
            try:
                started = time.monotonic()
                async with asyncio.timeout(remaining):
                    resp = await self._client.post(f"{url}/v1/completions", json=payload)
                self._clear_down(url, started)
                return resp.status_code, resp.json()
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                # The request never reached this replica, so trying the next one is safe.
                log.warning("upstream %s unreachable: %s", _redact(url), exc)
                self._mark_down(url)
                if attempt + 1 == attempts:
                    return 502, {"detail": "upstream unavailable"}
            except (httpx.TimeoutException, TimeoutError):
                # A slow completion is not an outage: don't let one caller's request
                # take the replica away from everyone else.
                log.warning("upstream %s timed out", _redact(url))
                return 504, {"detail": "upstream timed out"}
            except (httpx.HTTPError, ValueError) as exc:
                log.warning("upstream %s failed: %s", _redact(url), type(exc).__name__)
                return 502, {"detail": "upstream error"}
        return 502, {"detail": "upstream unavailable"}

    async def aclose(self) -> None:
        await self._client.aclose()
