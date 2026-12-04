import asyncio
from itertools import cycle

import httpx

from .config import hedge_budget_ratio, hedge_delay_s, hedge_max_attempts, upstream_urls

_BUDGET_BURST = 10.0
_MIN_HEDGE_DELAY = 0.005


class UpstreamPool:
    """Round-robin pool that hedges slow requests.

    If an attempt has not answered within `hedge_delay` seconds, the same
    payload is also sent to the next replica in the rotation and the first
    answer wins; the losing attempts are cancelled. Attempts that fail
    (transport error, 429 or 5xx) are replaced immediately. Every extra attempt is
    paid for from a token bucket that earns `hedge_budget` tokens per request,
    which caps the extra backend load when the whole fleet is slow or failing.
    """

    def __init__(self, urls: list[str] | None = None,
                 transport: httpx.AsyncBaseTransport | None = None,
                 hedge_delay: float | None = None,
                 max_attempts: int | None = None,
                 hedge_budget: float | None = None):
        urls = urls or upstream_urls()
        self._urls = urls
        self._starts = cycle(range(len(urls)))
        self._client = httpx.AsyncClient(timeout=None, transport=transport)
        # floor the delay so a spent budget cannot turn the hedge timer into a busy loop
        delay = hedge_delay_s() if hedge_delay is None else hedge_delay
        self._hedge_delay = max(_MIN_HEDGE_DELAY, delay)
        attempts = hedge_max_attempts() if max_attempts is None else max_attempts
        self._max_attempts = max(1, attempts)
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
        start = next(self._starts)
        # the primary is plain round-robin; extra attempts go to the replicas after it
        candidates = list(dict.fromkeys(self._urls[start:] + self._urls[:start]))
        candidates = candidates[:self._max_attempts]
        pending: set[asyncio.Task] = set()
        hedges: set[asyncio.Task] = set()
        failure: tuple[int, dict] | None = None
        error: BaseException | None = None
        launch: str | None = "primary"
        denied = False
        try:
            while True:
                if launch and candidates and launch != "primary" and not self._tokens >= 1:
                    launch = None
                    if not denied:
                        self.stats["budget_denied"] += 1
                        denied = True
                if launch and candidates:
                    task = asyncio.create_task(self._attempt(candidates.pop(0), payload))
                    pending.add(task)
                    if launch != "primary":
                        self._tokens -= 1
                        self.stats[launch] += 1
                    if launch == "hedges":
                        if not hedges:
                            self.stats["hedged_requests"] += 1
                        hedges.add(task)
                launch = None
                if not pending:
                    break
                done, pending = await asyncio.wait(
                    pending, timeout=self._hedge_delay if candidates else None,
                    return_when=asyncio.FIRST_COMPLETED)
                if not done:
                    launch = "hedges"
                    continue
                winner: asyncio.Task | None = None
                for task in done:
                    if task.exception() is not None:
                        error = task.exception()
                    elif task.result()[0] < 500 and task.result()[0] != 429:
                        winner = winner or task
                    else:
                        failure = task.result()
                if winner is not None:
                    if winner in hedges:
                        self.stats["hedge_wins"] += 1
                    return winner.result()
                launch = "failovers"
        finally:
            for task in pending:
                task.cancel()
        if failure is None:
            raise error
        return failure

    async def aclose(self) -> None:
        await self._client.aclose()
