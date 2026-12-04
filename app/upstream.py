import asyncio
from itertools import cycle

import httpx

from .config import hedge_budget_ratio, hedge_delay_s, hedge_max_attempts, upstream_urls

_BUDGET_BURST = 10.0


class UpstreamPool:
    """Round-robin pool that hedges slow requests.

    If an attempt has not answered within `hedge_delay` seconds, the same
    payload is also sent to the next replica in the rotation and the first
    answer wins; the losing attempts are cancelled. Attempts that fail
    (transport error or 5xx) are replaced immediately. Hedges are paid for from
    a token bucket that earns `hedge_budget` tokens per request, which caps the
    extra backend load when the whole fleet is slow.
    """

    def __init__(self, urls: list[str] | None = None,
                 transport: httpx.AsyncBaseTransport | None = None,
                 hedge_delay: float | None = None,
                 max_attempts: int | None = None,
                 hedge_budget: float | None = None):
        urls = urls or upstream_urls()
        self._urls = cycle(urls)
        self._client = httpx.AsyncClient(timeout=None, transport=transport)
        self._hedge_delay = hedge_delay_s() if hedge_delay is None else hedge_delay
        attempts = hedge_max_attempts() if max_attempts is None else max_attempts
        self._max_attempts = max(1, min(attempts, len(urls)))
        self._hedge_budget = hedge_budget_ratio() if hedge_budget is None else hedge_budget
        self._tokens = _BUDGET_BURST
        self.stats = {"requests": 0, "hedged_requests": 0, "hedges": 0,
                      "hedge_wins": 0, "failovers": 0, "budget_denied": 0}

    async def _attempt(self, url: str, payload: dict) -> tuple[int, dict]:
        resp = await self._client.post(f"{url}/v1/completions", json=payload)
        return resp.status_code, resp.json()

    async def forward(self, payload: dict) -> tuple[int, dict]:
        self.stats["requests"] += 1
        self._tokens = min(self._tokens + self._hedge_budget, _BUDGET_BURST)
        tried: list[str] = []
        pending: set[asyncio.Task] = set()
        first: asyncio.Task | None = None
        failure: tuple[int, dict] | BaseException | None = None
        denied = False
        try:
            while True:
                attempts_left = len(tried) < self._max_attempts
                if not pending:
                    if not attempts_left:
                        break
                    if tried:
                        self.stats["failovers"] += 1
                    url = next(u for u in self._urls if u not in tried)
                    tried.append(url)
                    task = asyncio.create_task(self._attempt(url, payload))
                    first = first or task
                    pending.add(task)
                    continue
                may_hedge = attempts_left and self._tokens >= 1
                if attempts_left and not may_hedge and not denied:
                    self.stats["budget_denied"] += 1
                    denied = True
                done, pending = await asyncio.wait(
                    pending, timeout=self._hedge_delay if may_hedge else None,
                    return_when=asyncio.FIRST_COMPLETED)
                if not done:
                    self._tokens -= 1
                    self.stats["hedges"] += 1
                    if len(tried) == 1:
                        self.stats["hedged_requests"] += 1
                    url = next(u for u in self._urls if u not in tried)
                    tried.append(url)
                    pending.add(asyncio.create_task(self._attempt(url, payload)))
                    continue
                for task in done:
                    if task.exception() is not None:
                        failure = task.exception()
                        continue
                    status, body = task.result()
                    if status < 500:
                        if task is not first:
                            self.stats["hedge_wins"] += 1
                        return status, body
                    failure = (status, body)
        finally:
            for task in pending:
                task.cancel()
        if isinstance(failure, BaseException):
            raise failure
        return failure

    async def aclose(self) -> None:
        await self._client.aclose()
