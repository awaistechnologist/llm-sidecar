"""Who asked, and saving one setting without undoing the rest."""

from __future__ import annotations

import json
import os
import shutil
import socket

import pytest

from llm_sidecar import caller, config as config_mod, ledger
from llm_sidecar.config import Config


def test_saving_one_setting_keeps_what_was_edited_since():
    stale = Config(default_budget="free", code_model="old")
    config_mod.save(Config(code_model="edited-later"))
    stale.default_budget = "cheap"
    config_mod.save(stale, only=("default_budget",))
    on_disk = json.loads(config_mod.CONFIG_FILE.read_text(encoding="utf-8"))
    assert on_disk["default_budget"] == "cheap" and on_disk["code_model"] == "edited-later"


def test_the_daemon_changes_only_what_it_was_asked_to():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from llm_sidecar.daemon import create_app
    client = TestClient(create_app(Config(code_model="old")), base_url="http://localhost:4001")
    config_mod.save(Config(code_model="new", models={"fast": "ollama/a"}))
    assert client.post("/config/tier", json={"tier": "balanced", "model": "ollama/b"}).status_code == 200
    on_disk = config_mod.load()
    assert on_disk.code_model == "new"
    assert on_disk.models == {"fast": "ollama/a", "balanced": "ollama/b"}


def test_a_tool_can_name_itself():
    assert caller.describe({"x-sidecar-caller": "quran bloom\n<b>"}, "127.0.0.1", 1) == "quran bloomb"


def test_a_remote_peer_is_not_looked_up(monkeypatch):
    monkeypatch.setattr(caller, "process_on_port", lambda port: pytest.fail("looked up"))
    assert caller.describe({"user-agent": "OpenAI/Python 2.0"}, "100.64.0.1", 5) == "OpenAI/Python"


@pytest.mark.skipif(os.name == "nt" or not (shutil.which("lsof") or os.path.exists("/usr/sbin/lsof")),
                    reason="needs lsof")
def test_a_local_process_is_named_without_its_path(tmp_path):
    import subprocess
    import sys
    server = socket.create_server(("127.0.0.1", 0))
    child = subprocess.Popen([sys.executable, "-c", (
        "import socket,time,sys;"
        f"s=socket.create_connection(('127.0.0.1',{server.getsockname()[1]}));time.sleep(20)")],
        cwd=tmp_path)
    try:
        conn, peer = server.accept()
        who = caller.process_on_port(peer[1])
        assert who.lower().startswith("python") and who.endswith(f"in {tmp_path.name}")
        assert str(tmp_path) not in who
        conn.close()
    finally:
        child.kill()
        child.wait()
        server.close()


def test_the_log_records_and_summarises_the_caller():
    token = caller.current.set("python in my-app")
    try:
        ledger.record("ollama/gemma3:27b", 1, 1, 0.0, operation="daemon")
    finally:
        caller.current.reset(token)
    assert ledger.summary()["by_caller"] == [
        {"caller": "python in my-app", "model": "ollama/gemma3:27b", "calls": 1}]


def test_a_daemon_request_reaches_the_log_with_its_caller(monkeypatch):
    """The name is set in middleware and read where the call is recorded."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from llm_sidecar import client as client_mod
    from llm_sidecar.daemon import create_app
    from llm_sidecar.types import Completion
    monkeypatch.setattr(client_mod, "complete", lambda messages, model, cfg, **k: Completion("ok", model))
    app = TestClient(create_app(Config(cache_enabled=False)), base_url="http://localhost:4001")
    r = app.post("/v1/chat/completions", headers={"X-Sidecar-Caller": "my-app"},
                 json={"model": "ollama/x", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    assert ledger.read()[-1]["caller"] == "my-app"
