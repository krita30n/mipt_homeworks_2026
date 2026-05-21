from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def clear_config_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in [
        'API_HOST',
        'API_KEY',
        'MODEL',
        'LIMIT_MESSAGE',
        'LIMIT_CHARS',
        'TEMPERATURE',
        'SYSTEM_PROMPT',
        'PROVIDER',
        'AUTO_PULL_MODEL',
        'OLLAMA_HOST',
        'MODEL_CHECK_TIMEOUT',
        'MODEL_PULL_TIMEOUT',
    ]:
        monkeypatch.delenv(key, raising=False)
