import pytest

from app.core.config import Settings


@pytest.fixture(autouse=True)
def _isolate_from_os_environment(monkeypatch):
    """Settings read OS environment variables as well as .env. Clear every one that
    maps to a setting (GROQ_API_KEY, STT_PROVIDER, ...) so results do not depend on
    the machine the tests run on."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
