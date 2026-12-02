import os

_DEFAULT = "http://localhost:9001,http://localhost:9002,http://localhost:9003"


def upstream_urls() -> list[str]:
    raw = os.environ.get("LLM_SERVICE_URLS", _DEFAULT)
    return [u.strip() for u in raw.split(",") if u.strip()]


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw else default


def upstream_connect_timeout() -> float:
    return _env_float("UPSTREAM_CONNECT_TIMEOUT_S", 2.0)


def upstream_read_timeout() -> float:
    return _env_float("UPSTREAM_READ_TIMEOUT_S", 60.0)


def upstream_write_timeout() -> float:
    return _env_float("UPSTREAM_WRITE_TIMEOUT_S", 10.0)


def upstream_pool_timeout() -> float:
    return _env_float("UPSTREAM_POOL_TIMEOUT_S", 5.0)


def upstream_total_timeout() -> float:
    return _env_float("UPSTREAM_TOTAL_TIMEOUT_S", 90.0)


def upstream_max_inflight() -> int:
    return _env_int("UPSTREAM_MAX_INFLIGHT", 64)


def upstream_failure_cooldown() -> float:
    return _env_float("UPSTREAM_FAILURE_COOLDOWN_S", 10.0)
