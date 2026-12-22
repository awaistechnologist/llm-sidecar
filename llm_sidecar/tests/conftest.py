import os
import socket

import pytest


@pytest.fixture(autouse=True)
def _private_data_dir(monkeypatch, tmp_path):
    """Keep account readings (claude-windows.json, claude-api-spend.json)
    out of the real data directory, in both directions: a test must not
    write the user's, and the user's must not decide a test. A real reading
    saying the subscription is out would make every claude/ test fail."""
    from llm_sidecar import ledger
    monkeypatch.setattr(ledger, "DATA_DIR", tmp_path / "data")
    # These are built from the directories at import, so moving DATA_DIR
    # alone left test runs writing to the real usage log and caches.
    from llm_sidecar import cache, catalogue
    monkeypatch.setattr(ledger, "LEDGER_FILE", tmp_path / "data" / "usage.jsonl")
    monkeypatch.setattr(cache, "_COMPLETIONS", tmp_path / "cache" / "completions")
    monkeypatch.setattr(cache, "_SEARCHES", tmp_path / "cache" / "searches")
    monkeypatch.setattr(cache, "_PAGES", tmp_path / "cache" / "pages")
    monkeypatch.setattr(catalogue, "_CACHE_FILE", tmp_path / "cache" / "openrouter-models.json")
    # Same for Anthropic credentials: a real `ant auth login` on this
    # machine must not switch claude-api/ on in a test, or reach the API.
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path / "anthropic"))
    # Settings are now saved when changed through the daemon, and the CLI
    # also tells a running daemon. Neither may touch the real ones.
    from llm_sidecar import cli, config
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "config" / "config.json")
    monkeypatch.setattr(cli, "_tell_daemon", lambda *a, **k: None)
    # Model sizes a local server has reported are remembered between runs.
    from llm_sidecar import local
    monkeypatch.setattr(local, "_SIZES_FILE", tmp_path / "cache" / "local-model-sizes.json")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    # What the developer has set for their own sidecar must not decide a test.
    for name in [n for n in os.environ if n.startswith("LLM_SIDECAR_") and "E2E" not in n and "INSTALL" not in n]:
        monkeypatch.delenv(name)
    for name in ("OPENROUTER_API_KEY", "OLLAMA_HOST", "SEARXNG_URL"):
        monkeypatch.delenv(name, raising=False)


# Where real services listen: Ollama, oMLX, LM Studio, EXO, SearXNG, a sidecar.
_REAL_PORTS = {11434, 8000, 1234, 52415, 8888, 4001, 10000, 14001}


@pytest.fixture(autouse=True)
def _offline(monkeypatch, request):
    """A test may use a server it started, and nothing else: with one of the
    real services running it would pass or fail by what that answers."""
    if "e2e" in request.node.nodeid:
        return
    real = socket.getaddrinfo

    def lookup(host, port, *a, **k):
        if host in ("127.0.0.1", "localhost", "::1", None, "") and port not in _REAL_PORTS:
            return real(host, port, *a, **k)
        raise socket.gaierror(socket.EAI_NONAME, f"tests are offline: {host}:{port}")
    monkeypatch.setattr(socket, "getaddrinfo", lookup)
