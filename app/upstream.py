import time
from collections import deque
from collections.abc import Callable
from statistics import median

import httpx

from .config import upstream_urls

_WINDOW = 32
_SAMPLE_TTL_S = 30.0
_PROBE_INTERVAL_S = 5.0
_FAILURE_PENALTY_S = 10.0


class _Replica:
    def __init__(self, url: str):
        self.url = url
        self.in_flight = 0
        self.samples: deque[tuple[float, float]] = deque(maxlen=_WINDOW)
        self.last_picked = 0


class UpstreamPool:
    """Latency-aware least-in-flight routing.

    Each replica is scored by its expected time to serve one more request:
    median of its recent latencies x (requests in flight + 1). The median
    ignores occasional slow outliers, so only a consistently slow replica is
    avoided; it still takes traffic once the faster ones are busy enough.
    An idle replica with no recent sample is probed, and samples expire, so a
    replica that was slow is picked up again once it recovers.
    """

    def __init__(self, urls: list[str] | None = None,
                 transport: httpx.AsyncBaseTransport | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 probe_interval: float = _PROBE_INTERVAL_S):
        self._replicas = [_Replica(u) for u in (urls or upstream_urls())]
        self._client = httpx.AsyncClient(timeout=None, transport=transport)
        self._clock = clock
        self._probe_interval = probe_interval
        self._picks = 0

    def _pick(self) -> _Replica:
        now = self._clock()
        for r in self._replicas:
            while r.samples and now - r.samples[0][0] > _SAMPLE_TTL_S:
                r.samples.popleft()
        stale = [
            r for r in self._replicas
            if r.in_flight == 0
            and (not r.samples or now - r.samples[-1][0] >= self._probe_interval)
        ]
        medians = {r: median(lat for _, lat in r.samples)
                   for r in self._replicas if r.samples}
        # a replica with no samples yet is assumed to be as fast as the best one
        unknown = min(medians.values(), default=0.0)
        replica = min(
            stale or self._replicas,
            key=lambda r: (
                medians.get(r, unknown) * (r.in_flight + 1),
                r.in_flight,
                r.last_picked,
            ),
        )
        self._picks += 1
        replica.last_picked = self._picks
        return replica

    async def forward(self, payload: dict) -> tuple[int, dict]:
        replica = self._pick()
        # built before any bookkeeping: an unencodable payload is not the replica's fault
        request = self._client.build_request(
            "POST", f"{replica.url}/v1/completions", json=payload)
        replica.in_flight += 1
        started = self._clock()
        latency = _FAILURE_PENALTY_S
        try:
            resp = await self._client.send(request)
            body = resp.json()
            if resp.status_code < 500:
                latency = self._clock() - started
            return resp.status_code, body
        finally:
            replica.in_flight -= 1
            replica.samples.append((self._clock(), latency))

    async def aclose(self) -> None:
        await self._client.aclose()
