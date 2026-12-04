"""In-memory cache for upstream completions, keyed by the exact request payload."""
import asyncio
import hashlib
import json
import os
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable

Result = tuple[int, dict]


class ResponseCache:
    """LRU + TTL cache with single-flight for concurrent identical requests.

    Only 200 responses are stored. `max_entries=0` disables caching entirely.
    """

    def __init__(self, max_entries: int | None = None, ttl_s: float | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.max_entries = (int(os.environ.get("LLM_CACHE_MAX_ENTRIES", "1024"))
                            if max_entries is None else max_entries)
        self.ttl_s = (float(os.environ.get("LLM_CACHE_TTL_S", "300"))
                      if ttl_s is None else ttl_s)
        self._clock = clock
        self._entries: OrderedDict[str, tuple[float, Result]] = OrderedDict()
        self._inflight: dict[str, asyncio.Task[Result]] = {}
        self.hits = 0
        self.coalesced = 0
        self.misses = 0

    async def get_or_fetch(self, payload: dict,
                           fetch: Callable[[dict], Awaitable[Result]]) -> tuple[Result, str]:
        """Return `(result, outcome)`; outcome is hit, coalesced, miss or bypass."""
        if self.max_entries <= 0:
            return await fetch(payload), "bypass"

        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        entry = self._entries.get(key)
        if entry is not None and entry[0] > self._clock():
            self._entries.move_to_end(key)
            self.hits += 1
            return entry[1], "hit"

        task = self._inflight.get(key)
        if task is None:
            self.misses += 1
            outcome = "miss"
            task = asyncio.ensure_future(self._fetch_and_store(key, payload, fetch))
            self._inflight[key] = task
        else:
            self.coalesced += 1
            outcome = "coalesced"
        # shield: one caller disconnecting must not cancel the fetch others wait on
        return await asyncio.shield(task), outcome

    async def _fetch_and_store(self, key: str, payload: dict,
                               fetch: Callable[[dict], Awaitable[Result]]) -> Result:
        try:
            result = await fetch(payload)
            if result[0] == 200:
                self._entries[key] = (self._clock() + self.ttl_s, result)
                self._entries.move_to_end(key)
                while len(self._entries) > self.max_entries:
                    self._entries.popitem(last=False)
            return result
        finally:
            del self._inflight[key]

    def stats(self) -> dict:
        total = self.hits + self.coalesced + self.misses
        return {
            "hits": self.hits,
            "coalesced": self.coalesced,
            "misses": self.misses,
            "hit_rate": round((self.hits + self.coalesced) / total, 4) if total else 0.0,
            "entries": len(self._entries),
            "max_entries": self.max_entries,
            "ttl_s": self.ttl_s,
        }
