"""`llm-sidecar code` and local-model thinking. No real Ollama, no real
agent: httpx and exec are replaced at the seam."""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest

from llm_sidecar.config import Config

GIB = 1024 ** 3


@pytest.fixture
def ollama(monkeypatch):
    from llm_sidecar import code

    state = {"version": "0.40.22", "models": {"qwen3.6:35b": 23 * GIB}, "loaded": {},
             "created": [], "unloaded": [], "free": 20.0}

    def get(url, timeout=None):
        if url.endswith("/api/version"):
            return NS(status_code=200, json=lambda: {"version": state["version"]})
        if url.endswith("/api/tags"):
            return NS(status_code=200, json=lambda: {"models": [
                {"name": n, "size": s} for n, s in state["models"].items()]})
        if url.endswith("/api/ps"):
            return NS(status_code=200, json=lambda: {"models": [
                {"name": n, "size": s} for n, s in state["loaded"].items()]})
        raise AssertionError(url)

    def post(url, json=None, timeout=None):
        if url.endswith("/api/create"):
            state["created"].append(json)
            state["models"][json["model"]] = state["models"][json["from"]]
            return NS(status_code=200, text="")
        if url.endswith("/api/generate"):
            state["unloaded"].append(json["model"])
            state["loaded"].pop(json["model"], None)
            state["free"] += 10
            return NS(status_code=200)
        raise AssertionError(url)

    monkeypatch.setattr(code.httpx, "get", get)
    monkeypatch.setattr(code.httpx, "post", post)
    monkeypatch.setattr(code, "qwen_binary", lambda: "/opt/homebrew/bin/qwen")
    from llm_sidecar import hardware
    monkeypatch.setattr(hardware, "available_now_gib", lambda: state["free"])
    return code, state


def test_the_variant_raises_the_context_once(ollama):
    code, state = ollama
    p = code.prepare(Config())
    assert p["variant"] == "sidecar-code-qwen3.6-35b-64k"
    assert state["created"] == [{"model": "sidecar-code-qwen3.6-35b-64k", "from": "qwen3.6:35b",
                                 "parameters": {"num_ctx": 65536}, "stream": False}]
    code.prepare(Config())
    assert len(state["created"]) == 1, "made again although it exists"


def test_settings_keep_everything_local_and_quiet(ollama):
    code, _ = ollama
    p = code.prepare(Config(), context=131072)
    s = json.loads(open(p["settings"], encoding="utf-8").read())
    prov = s["modelProviders"]["openai"][0]
    assert prov["baseUrl"] == "http://localhost:11434/v1"
    assert prov["generationConfig"]["contextWindowSize"] == 131072
    assert s["security"]["auth"]["selectedType"] == "openai"
    assert s["model"]["name"] == p["variant"] == "sidecar-code-qwen3.6-35b-128k"
    assert s["privacy"]["usageStatisticsEnabled"] is False
    assert s["telemetry"]["enabled"] is False
    assert s["general"]["enableAutoUpdate"] is False
    assert s["model"]["catalogRefresh"] is False
    # Its own folder, never the user's ~/.qwen.
    assert ".qwen" not in p["settings"]


def test_the_agent_cannot_be_redirected_to_a_cloud_provider(ollama):
    code, _ = ollama
    env = code.child_env({"OPENAI_BASE_URL": "https://api.example.com", "OPENAI_API_KEY": "sk-x",
                          "DASHSCOPE_API_KEY": "d", "PATH": "/usr/bin"})
    assert "OPENAI_BASE_URL" not in env and "OPENAI_API_KEY" not in env
    assert "DASHSCOPE_API_KEY" not in env and env["PATH"] == "/usr/bin"
    assert env["QWEN_HOME"] == str(code.home()) and env["QWEN_CODE_MODELS_DEV_REFRESH"] == "off"


def test_missing_pieces_say_how_to_fix_them(ollama, monkeypatch):
    code, state = ollama
    msgs = []
    state["models"] = {}
    assert code.run(Config(), check=True, out=msgs.append) == 1
    assert "ollama pull qwen3.6:35b" in msgs[-1]
    state["version"] = "0.9.6"
    assert code.run(Config(), check=True, out=msgs.append) == 1
    assert "brew upgrade ollama" in msgs[-1]
    monkeypatch.setattr(code, "qwen_binary", lambda: None)
    assert code.run(Config(), check=True, out=msgs.append) == 1
    assert "brew install qwen-code" in msgs[-1]


def test_other_models_are_unloaded_to_make_room(ollama):
    code, state = ollama
    state["free"], state["loaded"] = 14.0, {"gemma3:27b": 17 * GIB}
    note = code.make_room(Config(), "qwen3.6:35b", "sidecar-code-qwen3.6-35b-64k")
    assert state["unloaded"] == ["gemma3:27b"] and "unloaded gemma3:27b" in note


def test_no_room_is_said_plainly(ollama):
    code, state = ollama
    state["free"] = 8.0
    note = code.make_room(Config(), "qwen3.6:35b", "sidecar-code-qwen3.6-35b-64k")
    assert "needs about 23 GiB" in note and "swap" in note


def test_run_starts_qwen_with_the_local_settings(ollama, monkeypatch):
    code, _ = ollama
    seen = {}
    monkeypatch.setattr(code.os, "execve", lambda exe, argv, env: seen.update(exe=exe, argv=argv, env=env))
    code.run(Config(), args=["--continue"], out=lambda s: None)
    assert seen["argv"] == ["/opt/homebrew/bin/qwen", "--continue"]
    assert seen["env"]["QWEN_HOME"].endswith("qwen-code")


def test_code_variants_stay_out_of_model_lists():
    from llm_sidecar import catalogue
    assert catalogue.is_specialised("sidecar-code-qwen3.6-35b-64k")
    assert not catalogue.is_specialised("qwen3.6:35b")


# ── local thinking models ────────────────────────────────────────────────


def _reply(content, reasoning="", finish="stop"):
    return NS(status_code=200, raise_for_status=lambda: None, headers={},
              json=lambda: {"choices": [{"finish_reason": finish, "message": {
                  "content": content, "reasoning": reasoning}}], "usage": {}})


def test_local_calls_ask_thinking_models_not_to_think(monkeypatch):
    from llm_sidecar import client

    sent = []
    monkeypatch.setattr(client.httpx, "post", lambda url, json=None, **k: sent.append(json) or _reply("ok"))
    client.complete([{"role": "user", "content": "x"}], "ollama/qwen3.6:35b", Config())
    assert sent[0]["reasoning_effort"] == "none"
    client.complete([{"role": "user", "content": "x"}], "ollama/qwen3.6:35b", Config(ollama_thinking=True))
    assert "reasoning_effort" not in sent[1]


def test_a_budget_spent_thinking_is_an_error_not_none(monkeypatch):
    """It used to come back as the text None: content null, all tokens spent
    in the reasoning field."""
    from llm_sidecar import client

    monkeypatch.setattr(client.httpx, "post",
                        lambda url, json=None, **k: _reply(None, "hmm " * 50, "length"))
    with pytest.raises(client.UpstreamError, match="thinking"):
        client.complete([{"role": "user", "content": "x"}], "nvidia/nemotron:free",
                        Config(openrouter_api_key="k"), retry_on_throttle=False)


def test_empty_content_without_reasoning_is_still_empty_text(monkeypatch):
    from llm_sidecar import client

    monkeypatch.setattr(client.httpx, "post", lambda url, json=None, **k: _reply(None))
    done = client.complete([{"role": "user", "content": "x"}], "ollama/llama3.2:1b", Config())
    assert done.text == ""


def test_settings_go_where_the_config_dir_points(ollama, tmp_path, monkeypatch):
    """code.home() once captured the config dir at import, so tests wrote
    into the real ~/.config/llm-sidecar."""
    from llm_sidecar import config as config_mod
    code, _ = ollama
    monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path / "elsewhere")
    p = code.prepare(Config())
    assert p["settings"].startswith(str(tmp_path / "elsewhere"))
