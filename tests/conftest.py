import pytest


@pytest.fixture(autouse=True)
def _isolated_db(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_DB_PATH", str(tmp_path / "app.db"))
    for name in ("LLM_CACHE_MAX_ENTRIES", "LLM_CACHE_TTL_S", "LLM_CACHE_COALESCE_MAX_S"):
        monkeypatch.delenv(name, raising=False)
