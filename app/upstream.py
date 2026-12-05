import asyncio
import time
from collections import deque
from collections.abc import Callable
from statistics import median

import httpx

from .config import hedge_budget_ratio, hedge_delay_s, hedge_max_attempts, upstream_urls

_WINDOW = 32
_SAMPLE_TTL_S = 30.0
_PROBE_INTERVAL_S = 5.0
_FAILURE_PENALTY_S = 10.0
_BUDGET_BURST = 10.0
_MIN_HEDGE_DELAY = 0.005


class _Replica:
    def __init__(self, url: str):
        self.url = url
        self.in_flight = 0
        self.samples: deque[tuple[float, float]] = deque(maxlen=_WINDOW)
        self.last_picked = 0


class UpstreamPool:
    """Latency-aware least-in-flight routing with hedging of slow requests.

    Each replica is scored by its expected time to serve one more request:
    median of its recent latencies x (requests in flight + 1). The median
    ignores occasional slow outliers, so only a consistently slow replica is
    avoided; it still takes traffic once the faster ones are busy enough.
    An idle replica with no recent sample is probed, and samples expire, so a
    replica that was slow is picked up again once it recovers.

    If an attempt has not answered within `hedge_delay` seconds, the same
    payload is also sent to the best-scoring replica not yet tried and the
    first answer wins; the losing attempts are cancelled. Attempts that fail
    (transport error, 429 or 5xx) are replaced immediately. Every extra attempt is
    paid for from a token bucket that earns `hedge_budget` tokens per request,
    which caps the extra backend load when the whole fleet is slow or failing.
    """

    def __init__(self, urls: list[str] | None = None,
                 transport: httpx.AsyncBaseTransport | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 probe_interval: float = _PROBE_INTERVAL_S,
                 hedge_delay: float | None = None,
                 max_attempts: int | None = None,
                 hedge_budget: float | None = None):
        self._replicas = [_Replica(u) for u in (urls or upstream_urls())]
        self._client = httpx.AsyncClient(timeout=None, transport=transport)
        self._clock = clock
        self._probe_interval = probe_interval
        self._picks = 0
        # floor the delay so a spent budget cannot turn the hedge timer into a busy loop
        delay = hedge_delay_s() if hedge_delay is None else hedge_delay
        self._hedge_delay = max(_MIN_HEDGE_DELAY, delay)
        attempts = hedge_max_attempts() if max_attempts is None else max_attempts
        self._max_attempts = max(1, attempts)
        self._hedge_budget = hedge_budget_ratio() if hedge_budget is None else hedge_budget
        self._tokens = _BUDGET_BURST
        self.stats = {"requests": 0, "hedged_requests": 0, "hedges": 0,
                      "hedge_wins": 0, "failovers": 0, "budget_denied": 0}

    def _pick(self, tried: set[str] = frozenset(), probe: bool = True) -> _Replica | None:
        """Best replica whose URL is not in `tried`; only a primary pick probes stale replicas."""
        now = self._clock()
        for r in self._replicas:
            while r.samples and now - r.samples[0][0] > _SAMPLE_TTL_S:
                r.samples.popleft()
        candidates = [r for r in self._replicas if r.url not in tried]
        if not candidates:
            return None
        stale = [
            r for r in candidates
            if probe and r.in_flight == 0
            and (not r.samples or now - r.samples[-1][0] >= self._probe_interval)
        ]
        medians = {r: median(lat for _, lat in r.samples)
                   for r in self._replicas if r.samples}
        # a replica with no samples yet is assumed to be as fast as the best one
        unknown = min(medians.values(), default=0.0)
        replica = min(
            stale or candidates,
            key=lambda r: (
                medians.get(r, unknown) * (r.in_flight + 1),
                r.in_flight,
                r.last_picked,
            ),
        )
        self._picks += 1
        replica.last_picked = self._picks
        return replica

    async def _attempt(self, replica: _Replica, request: httpx.Request,
                       started: float) -> tuple[int, dict]:
        latency: float | None = _FAILURE_PENALTY_S
        try:
            resp = await self._client.send(request)
            body = resp.json()
            # a fast 429 or 5xx must not make the replica look fast
            if resp.status_code < 500 and resp.status_code != 429:
                latency = self._clock() - started
            return resp.status_code, body
        except asyncio.CancelledError:
            # lost to another attempt: its age is a lower bound on its latency, which
            # only says something about the replica if it was slow enough to be hedged
            latency = self._clock() - started
            if latency < self._hedge_delay:
                latency = None
            raise
        finally:
            replica.in_flight -= 1
            if latency is not None:
                replica.samples.append((self._clock(), latency))

    async def forward(self, payload: dict) -> tuple[int, dict]:
        self.stats["requests"] += 1
        self._tokens = min(self._tokens + self._hedge_budget, _BUDGET_BURST)
        tried: set[str] = set()
        pending: set[asyncio.Task] = set()
        hedges: set[asyncio.Task] = set()
        failure: tuple[int, dict] | None = None
        error: BaseException | None = None
        launch: str | None = "primary"
        denied = False
        try:
            while True:
                more = len(tried) < self._max_attempts and any(
                    r.url not in tried for r in self._replicas)
                if launch and more and launch != "primary" and not self._tokens >= 1:
                    launch = None
                    if not denied:
                        self.stats["budget_denied"] += 1
                        denied = True
                if launch and more:
                    replica = self._pick(tried, probe=launch == "primary")
                    # built before any bookkeeping: an unencodable payload is not the replica's fault
                    request = self._client.build_request(
                        "POST", f"{replica.url}/v1/completions", json=payload)
                    tried.add(replica.url)
                    # counted here, not in the task, so concurrent picks see it at once
                    replica.in_flight += 1
                    task = asyncio.create_task(
                        self._attempt(replica, request, self._clock()))
                    pending.add(task)
                    if launch != "primary":
                        self._tokens -= 1
                        self.stats[launch] += 1
                    if launch == "hedges":
                        if not hedges:
                            self.stats["hedged_requests"] += 1
                        hedges.add(task)
                    more = len(tried) < self._max_attempts and any(
                        r.url not in tried for r in self._replicas)
                launch = None
                if not pending:
                    break
                done, pending = await asyncio.wait(
                    pending, timeout=self._hedge_delay if more else None,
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
            # let cancelled attempts unwind so their replicas stop counting as busy
            await asyncio.gather(*pending, return_exceptions=True)
        if failure is None:
            raise error
        return failure

    async def aclose(self) -> None:
        await self._client.aclose()
