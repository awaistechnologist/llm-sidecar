"""Tool calling through the library and the daemon. The provider is a fake
that records what it was sent and answers with a tool call."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from llm_sidecar import Sidecar, cache, catalogue, client, daemon, ledger, local, picker
from llm_sidecar.config import Config
from llm_sidecar.types import ModelInfo, Pick, SidecarError

SERVER = "http://127.0.0.1:8000"
MODEL = "local/omlx/qwen"
TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a file",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                   "required": ["path"]}}}]
CALL = {"id": "call_1", "type": "function",
        "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}


class Provider:
    """Answers a chat completion with a tool call when tools were offered."""

    def __init__(self):
        self.sent: list[dict] = []
        self.refuse_fields: tuple = ()

    def post(self, url, json=None, headers=None, timeout=None, **k):
        self.sent.append(dict(json))
        request = httpx.Request("POST", url)
        if any(f in json for f in self.refuse_fields):
            return httpx.Response(422, json={"detail": "extra fields not permitted"}, request=request)
        if json.get("tools"):
            message = {"role": "assistant", "content": None, "tool_calls": [CALL],
                       "reasoning_content": "I should read it."}
            finish = "tool_calls"
        else:
            message, finish = {"role": "assistant", "content": "plain"}, "stop"
        return httpx.Response(200, request=request, json={
            "choices": [{"message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}})


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_COMPLETIONS", tmp_path / "completions")
    monkeypatch.setattr(ledger, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(ledger, "LEDGER_FILE", tmp_path / "data" / "usage.jsonl")
    monkeypatch.setattr(local, "_plain", set())
    return Config(local_servers={"omlx": SERVER}, retry_delays=())


@pytest.fixture
def provider(monkeypatch):
    p = Provider()
    monkeypatch.setattr(httpx, "post", p.post)
    return p


@pytest.fixture
def api(cfg, provider):
    from fastapi.testclient import TestClient
    return TestClient(daemon.create_app(cfg), base_url="http://localhost")


# ── the library ──────────────────────────────────────────────────────────


def test_tools_go_to_the_provider_and_its_calls_come_back(cfg, provider):
    done = Sidecar(cfg).complete("Read a.py", model=MODEL, tools=TOOLS, tool_choice="auto")
    sent = provider.sent[0]
    assert sent["tools"] == TOOLS and sent["tool_choice"] == "auto"
    assert done.tool_calls == [CALL] and done.finish_reason == "tool_calls"
    assert done.text == "" and done.reasoning == "I should read it."


def test_a_conversation_keeps_its_tool_calls_and_results(cfg, provider):
    convo = [
        {"role": "user", "content": "Read a.py"},
        {"role": "assistant", "content": None, "tool_calls": [CALL]},
        {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"},
        {"role": "user", "content": [{"type": "text", "text": "and this"}]},
    ]
    Sidecar(cfg).complete(messages=convo, model=MODEL, tools=TOOLS)
    sent = provider.sent[0]["messages"]
    assert sent[1] == {"role": "assistant", "content": None, "tool_calls": [CALL]}
    assert sent[2] == {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}
    assert sent[3]["content"] == [{"type": "text", "text": "and this"}]


def test_a_message_with_no_content_and_no_tool_calls_is_sent_as_empty_text():
    assert client.build_messages(messages=[{"role": "assistant"}]) == [
        {"role": "assistant", "content": ""}]


def test_only_listed_fields_are_passed_on():
    kept = client.request_extras({"stop": ["\n"], "seed": 7, "user": "someone@example.com",
                                  "metadata": {"x": 1}, "top_p": None})
    assert kept == {"stop": ["\n"], "seed": 7}


def test_a_call_with_tools_is_never_served_from_the_cache(cfg, provider):
    sc = Sidecar(cfg)
    for _ in range(2):
        assert not sc.complete("Read a.py", model=MODEL, tools=TOOLS, temperature=0).cached
    assert len(provider.sent) == 2


def test_the_cache_tells_one_response_format_from_another(cfg, provider):
    sc = Sidecar(cfg)
    schema = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}}
    assert not sc.complete("q", model=MODEL, temperature=0).cached
    assert not sc.complete("q", model=MODEL, temperature=0, response_format=schema).cached
    assert not sc.complete("q", model=MODEL, temperature=0, extra={"stop": ["."]}).cached
    assert sc.complete("q", model=MODEL, temperature=0, response_format=schema).cached
    assert sc.complete("q", model=MODEL, temperature=0).cached


def test_the_callers_thinking_setting_replaces_ours(cfg, provider):
    sc = Sidecar(cfg)
    sc.complete("q", model=MODEL)
    assert provider.sent[-1]["enable_thinking"] is False          # ours, by default
    sc.complete("q", model=MODEL, extra={"reasoning_effort": "high"})
    sent = provider.sent[-1]
    assert sent["reasoning_effort"] == "high" and "enable_thinking" not in sent


def test_a_strict_server_refusing_the_callers_thinking_field_is_retried_once(cfg, provider):
    """The retry has to drop the caller's copy too, or it never ends."""
    provider.refuse_fields = tuple(local.NO_THINK)
    done = Sidecar(cfg).complete("q", model=MODEL, extra={"enable_thinking": True, "seed": 3})
    assert done.text == "plain" and len(provider.sent) == 2
    assert provider.sent[1]["seed"] == 3 and "enable_thinking" not in provider.sent[1]


@pytest.mark.parametrize("model", ["claude/sonnet", "claude-api/claude-sonnet-5-5"])
def test_claude_is_text_only_and_says_so(cfg, model):
    with pytest.raises(SidecarError, match="cannot be given tools"):
        client.complete([{"role": "user", "content": "x"}], model, cfg, extra={"tools": TOOLS})
    with pytest.raises(SidecarError, match="cannot be given tools"):
        client.complete([{"role": "tool", "tool_call_id": "c", "content": "x"}], model, cfg)


def test_auto_pick_for_tools_skips_models_that_do_not_take_them(cfg, monkeypatch):
    raw = [{"id": "a/qwen-chat:free", "pricing": {"prompt": "0", "completion": "0"},
            "context_length": 9000, "supported_parameters": ["temperature"]},
           {"id": "b/qwen-agent:free", "pricing": {"prompt": "0", "completion": "0"},
            "context_length": 8000, "supported_parameters": ["tools", "temperature"]},
           {"id": "c/qwen-unknown:free", "pricing": {"prompt": "0", "completion": "0"},
            "context_length": 7000}]
    models = catalogue._parse(raw)
    assert [m.tools for m in models] == [False, True, True]
    monkeypatch.setattr(catalogue, "openrouter_models", lambda config, force_refresh=False: models)
    monkeypatch.setattr(catalogue, "ollama_models", lambda config: [])
    monkeypatch.setattr(local, "models", lambda config: [])
    cfg.openrouter_api_key = "sk-or-test"
    assert picker.candidates(cfg, "free")[0] == "a/qwen-chat:free"
    assert picker.candidates(cfg, "free", tools=True) == ["b/qwen-agent:free", "c/qwen-unknown:free"]


def test_a_tools_pick_is_remembered_apart_from_a_plain_one(cfg, monkeypatch):
    asked = []

    def pick(config, budget=None, tools=False, **k):
        asked.append(tools)
        return Pick("m/agent" if tools else "m/chat", "m")

    monkeypatch.setattr(picker, "pick", pick)
    sc = Sidecar(cfg)
    assert sc.model_for() == "m/chat" and sc.model_for(tools=True) == "m/agent"
    assert sc.model_for() == "m/chat" and asked == [False, True]


# ── streaming ────────────────────────────────────────────────────────────


class _Lines:
    status_code = 200

    def __init__(self, frames):
        self.frames = frames

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def raise_for_status(self):
        pass

    async def aiter_lines(self):
        for f in self.frames:
            yield "data: " + (f if isinstance(f, str) else json.dumps(f))


class _StreamClient:
    def __init__(self, frames):
        self.frames, self.sent = frames, []

    def stream(self, method, url, json=None, headers=None):
        self.sent.append(json)
        return _Lines(self.frames)

    async def aclose(self):
        pass


def _delta(delta, finish=None):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


FRAMES = [
    _delta({"role": "assistant", "content": ""}),
    _delta({"reasoning_content": "Read it."}),
    _delta({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                            "function": {"name": "read_file", "arguments": ""}}]}),
    _delta({"tool_calls": [{"index": 0, "function": {"arguments": '{"path":'}}]}),
    _delta({"tool_calls": [{"index": 0, "function": {"arguments": ' "a.py"}'}}]}),
    _delta({}, finish="tool_calls"),
    {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}},
    "[DONE]",
]


def test_a_stream_carries_reasoning_tool_call_fragments_and_the_finish_reason(cfg):
    http = _StreamClient(FRAMES)

    async def drain():
        return [e async for e in client.stream(
            [{"role": "user", "content": "Read a.py"}], MODEL, cfg, client=http,
            extra={"tools": TOOLS}, response_format={"type": "json_object"})]

    events = asyncio.run(drain())
    assert [e["type"] for e in events] == [
        "reasoning", "tool_calls", "tool_calls", "tool_calls", "finish", "usage"]
    arguments = "".join(e["delta"][0]["function"]["arguments"]
                        for e in events if e["type"] == "tool_calls")
    assert json.loads(arguments) == {"path": "a.py"}
    assert events[4]["reason"] == "tool_calls"
    assert http.sent[0]["tools"] == TOOLS and http.sent[0]["response_format"] == {"type": "json_object"}


# ── the daemon ───────────────────────────────────────────────────────────


def test_the_daemon_passes_tools_through_and_returns_the_call(api, provider):
    r = api.post("/v1/chat/completions", json={
        "model": MODEL, "tools": TOOLS, "tool_choice": "auto", "stop": ["</done>"],
        "user": "someone@example.com", "max_completion_tokens": 77,
        "messages": [{"role": "user", "content": "Read a.py"}]})
    assert r.status_code == 200, r.text
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["tool_calls"] == [CALL] and choice["message"]["content"] is None
    assert choice["message"]["reasoning_content"] == "I should read it."
    sent = provider.sent[0]
    assert sent["tools"] == TOOLS and sent["stop"] == ["</done>"] and sent["max_tokens"] == 77
    assert "user" not in sent                      # who is asking stays here


def test_the_daemon_gives_an_agent_room_when_it_names_no_limit(api, provider):
    msgs = [{"role": "user", "content": "x"}]
    api.post("/v1/chat/completions", json={"model": MODEL, "messages": msgs})
    api.post("/v1/chat/completions", json={"model": MODEL, "messages": msgs, "tools": TOOLS})
    assert [s["max_tokens"] for s in provider.sent] == [
        daemon.DEFAULT_MAX_TOKENS, daemon.DEFAULT_MAX_TOKENS_TOOLS]


def test_the_daemon_takes_the_second_turn_of_a_tool_conversation(api, provider):
    r = api.post("/v1/chat/completions", json={"model": MODEL, "messages": [
        {"role": "user", "content": "Read a.py"},
        {"role": "assistant", "content": None, "tool_calls": [CALL]},
        {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]})
    assert r.status_code == 200, r.text
    assert provider.sent[0]["messages"][2]["tool_call_id"] == "call_1"
    assert r.json()["choices"][0]["message"] == {"role": "assistant", "content": "plain"}


def test_the_daemon_refuses_a_message_with_no_role(api):
    r = api.post("/v1/chat/completions", json={"model": MODEL, "messages": [{"content": "x"}]})
    assert r.status_code == 400


def test_the_daemon_streams_tool_calls_in_the_standard_shape(api, monkeypatch):
    seen = {}

    async def fake_stream(messages, model, config, **k):
        seen.update(k)
        yield {"type": "reasoning", "text": "Read it."}
        yield {"type": "tool_calls", "delta": [{"index": 0, "id": "call_1", "type": "function",
                                               "function": {"name": "read_file", "arguments": "{}"}}]}
        yield {"type": "finish", "reason": "tool_calls"}

    monkeypatch.setattr(client, "stream", fake_stream)
    r = api.post("/v1/chat/completions", json={
        "model": MODEL, "stream": True, "tools": TOOLS,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": "Read a.py"}]})
    frames = [json.loads(line[6:]) for line in r.text.splitlines()
              if line.startswith("data: ") and line[6:].strip() != "[DONE]"]
    deltas = [f["choices"][0]["delta"] for f in frames if f["choices"]]
    assert {"reasoning_content": "Read it."} in deltas
    assert any(d.get("tool_calls", [{}])[0].get("id") == "call_1" for d in deltas)
    assert frames[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert seen["extra"]["tools"] == TOOLS and seen["response_format"] == {"type": "json_object"}
    assert seen["max_tokens"] == daemon.DEFAULT_MAX_TOKENS_TOOLS
