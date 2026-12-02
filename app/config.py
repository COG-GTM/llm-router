import os

_DEFAULT = "http://127.0.0.1:9001,http://127.0.0.1:9002,http://127.0.0.1:9003"


def upstream_urls() -> list[str]:
    raw = os.environ.get("LLM_SERVICE_URLS", _DEFAULT)
    return [u.strip() for u in raw.split(",") if u.strip()]
