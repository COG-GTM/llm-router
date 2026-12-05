import os

_DEFAULT = "http://localhost:9001,http://localhost:9002,http://localhost:9003"


def upstream_urls() -> list[str]:
    raw = os.environ.get("LLM_SERVICE_URLS", _DEFAULT)
    return [u.strip() for u in raw.split(",") if u.strip()]


def hedge_delay_s() -> float:
    """How long an upstream attempt may run before a second replica is tried."""
    return float(os.environ.get("HEDGE_DELAY_MS", "300")) / 1000


def hedge_max_attempts() -> int:
    """Attempts per request including the first; 1 disables hedging and failover."""
    return int(os.environ.get("HEDGE_MAX_ATTEMPTS", "3"))


def hedge_budget_ratio() -> float:
    """Extra attempts (hedges and failovers) allowed per request on average (cap on extra backend load)."""
    return float(os.environ.get("HEDGE_BUDGET_RATIO", "0.6"))
