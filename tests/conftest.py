"""Автоматическая изоляция тестового окружения от пользовательской памяти и сетевых переменных."""

from __future__ import annotations

import pytest

_STRIP_ENV_VARS = (
    "EPOCH_MEMORY_EMBED_URL",
    "EPOCH_MEMORY_EMBED_MODEL",
    "EPOCH_MEMORY_EMBED_API_KEY",
    "EPOCH_MEMORY_GUARD_URL",
    "EPOCH_MEMORY_GUARD_MODEL",
    "EPOCH_MEMORY_GUARD_API_KEY",
    "EPOCH_MEMORY_DEFAULT_TRUST",
    "EPOCH_MEMORY_READ_ONLY",
    "EPOCH_MEMORY_SESSION_ID",
    "EPOCH_MEMORY_PLATFORM",
)


@pytest.fixture(autouse=True)
def _isolate_epoch_memory_env(tmp_path, monkeypatch):
    """Гарантирует, что ни один тест (и его дочерние процессы) не заденет ~/.epoch-memory."""
    sandbox_home = tmp_path / "_isolated_epoch_home"
    monkeypatch.setenv("EPOCH_MEMORY_HOME", str(sandbox_home))
    for var in _STRIP_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
