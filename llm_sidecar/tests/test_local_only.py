"""local_only: nothing of the caller's leaves this machine."""

from __future__ import annotations

import httpx
import pytest

from llm_sidecar import Sidecar, client, local, local_only, private, split
from llm_sidecar.config import Config
from llm_sidecar.private import LocalOnlyError

MSGS = [{"role": "user", "content": "private text"}]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Nothing here may post anywhere; a refusal has to come first."""
    def refuse(*a, **k):
        pytest.fail(f"a request was sent: {a[:2]}")
    monkeypatch.setattr(httpx, "post", refuse)
    monkeypatch.setattr(httpx, "stream", refuse)
    for name in ("http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)


def config(**kw):
    kw.setdefault("local_servers", {"omlx": "http://127.0.0.1:8000",
                                    "far": "http://192.168.1.9:8000",
                                    "trick": "http://127.example.com:8000"})
    return Config(openrouter_api_key="sk-or-test", **kw)


@pytest.fixture
def servers_answer(monkeypatch):
    monkeypatch.setattr(local, "is_cluster", lambda srv: srv.name == "exo")
    monkeypatch.setattr(split, "leaves_this_mac", lambda srv, wire: False)


@pytest.mark.parametrize("model", [
    "nvidia/nemotron:free", "openai/gpt-5", "claude/sonnet", "claude-api/claude-opus-5-5",
    "local/far/m", "local/trick/m", "local/nobody/m", "ollama/gpt-oss:120b-cloud"])
def test_anything_elsewhere_is_refused(model, servers_answer):
    with local_only(), pytest.raises(LocalOnlyError):
        client.complete(MSGS, model, config())


def test_a_server_on_this_machine_is_allowed(servers_answer):
    assert private.why_not("local/omlx/m", config()) is None


def test_a_server_that_cannot_be_asked_is_not_trusted(monkeypatch):
    monkeypatch.setattr(local, "_get", lambda *a: None)
    assert private.why_not("local/omlx/m", config())


def test_a_cluster_is_refused(monkeypatch):
    monkeypatch.setattr(local, "_get", lambda *a: {"data": [{"owned_by": "exo"}]})
    assert "other machines" in private.why_not("local/omlx/m", config())


def test_a_proxy_is_refused(servers_answer, monkeypatch):
    monkeypatch.setenv("http_proxy", "http://proxy.example:3128")
    assert "proxy" in private.why_not("local/omlx/m", config())
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    assert private.why_not("local/omlx/m", config()) is None


def test_a_picture_by_address_is_refused(servers_answer):
    message = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]
    with local_only(), pytest.raises(LocalOnlyError):
        client.complete(message, "local/omlx/m", config())


def test_web_and_cloud_capabilities_refuse():
    sidecar = Sidecar(config())
    with local_only():
        for call in (lambda: sidecar.search("x"), lambda: sidecar.read_url("https://x.test"),
                     lambda: sidecar.answer("x"), lambda: sidecar.verify(["x"])):
            with pytest.raises(LocalOnlyError):
                call()
    with pytest.raises(LocalOnlyError):
        sidecar.complete("x", model="openai/gpt-5", local_only=True)
    assert not private.active(), "the rule ends with the request"


def test_a_cloud_pin_is_passed_over_and_the_rule_follows_threads(servers_answer, monkeypatch):
    from llm_sidecar import picker
    from llm_sidecar.types import Pick
    monkeypatch.setattr(picker, "pick", lambda *a, **k: Pick("local/omlx/m", "free", True))
    sidecar = Sidecar(config(models={"balanced": "openai/gpt-5"}))
    assert sidecar.model_for("balanced") == "openai/gpt-5"
    with local_only():
        assert sidecar.model_for("balanced") == "local/omlx/m"
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(2) as pool:
            assert list(pool.map(private.in_context(lambda _: private.active()), range(4))) == [True] * 4


def test_the_daemon_enforces_it(servers_answer, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from llm_sidecar.daemon import create_app
    from llm_sidecar.types import Completion
    monkeypatch.setattr(client, "complete", lambda m, model, c, **k: (
        private.check_model(model, c), Completion("ok", model))[1])
    app = TestClient(create_app(config(cache_enabled=False)), base_url="http://localhost:4001")
    body = {"model": "openai/gpt-5", "messages": MSGS, "local_only": True}
    for payload in (body, {**body, "stream": True}):
        r = app.post("/v1/chat/completions", json=payload)
        assert r.status_code == 400 and "local_only" in r.json()["detail"]
    r = app.post("/v1/chat/completions", json={**body, "model": "local/omlx/m"})
    assert r.json()["x_sidecar"]["local_only"] is True
    r = app.post("/ops/search", json={"query": "x"}, headers={"X-Sidecar-Local-Only": "1"})
    assert r.status_code == 400 and "local_only" in r.json()["detail"]
    r = app.post("/v1/chat/completions", json={"model": "local/omlx/m", "messages": MSGS})
    assert r.json()["x_sidecar"]["local_only"] is False, "it must not carry over"


@pytest.mark.parametrize("asked", ["auto", "balanced", "free", "local/omlx/m"])
def test_a_streamed_request_keeps_the_rule_from_the_body_alone(asked, servers_answer,
                                                              monkeypatch):
    """The stream runs outside the endpoint's context, so the flag has to be
    carried into it. A cloud pin is what `auto` would otherwise take."""
    pytest.importorskip("fastapi")
    import json

    from fastapi.testclient import TestClient

    from llm_sidecar import picker
    from llm_sidecar.daemon import create_app
    from llm_sidecar.types import Pick, Usage

    sent = []

    async def stream(messages, model, cfg, **kwargs):
        private.check_model(model, cfg)
        sent.append((model, private.active()))
        yield {"type": "token", "text": "ok"}
        yield {"type": "usage", "usage": Usage(prompt_tokens=1, completion_tokens=1)}

    monkeypatch.setattr(client, "stream", stream)
    monkeypatch.setattr(picker, "pick", lambda *a, **k: Pick(
        "local/omlx/m" if private.active() else "openai/gpt-5", "free", True))
    pins = {tier: "openai/gpt-5" for tier in ("fast", "balanced", "powerful")}
    app = TestClient(create_app(config(models=pins)), base_url="http://localhost:4001")
    body = {"model": asked, "stream": True, "messages": MSGS}

    text = app.post("/v1/chat/completions", json={**body, "local_only": True}).text
    frames = [json.loads(line[6:]) for line in text.splitlines()
              if line.startswith("data: {")]
    assert sent == [("local/omlx/m", True)], text
    assert frames[-1]["x_sidecar"]["local_only"] is True

    if asked == "auto":
        sent.clear()
        app.post("/v1/chat/completions", json=body)
        assert sent == [("openai/gpt-5", False)], "and it must not carry over"
