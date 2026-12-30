"""Local servers that speak the OpenAI API (local.py). No real server:
httpx is replaced by a small fake that answers like oMLX, like a server that
lists ids only, or like one that is not running."""

from __future__ import annotations

import json
import os

import httpx
import pytest

from llm_sidecar import local
from llm_sidecar.config import Config
from llm_sidecar.types import ModelInfo, SidecarError

GIB = 1024 ** 3
OMLX = "http://127.0.0.1:8000"
PLAIN = "http://127.0.0.1:8080"


class Fake:
    """Two servers. `omlx` reports sizes and what is loaded; `plain` lists
    ids only, like mlx-lm or llama.cpp."""

    def __init__(self):
        self.down: set[str] = set()
        self.strict: set[str] = set()      # reject fields they do not know
        self.posts: list[tuple[str, dict, dict]] = []
        self.gets: list[str] = []
        self.status = [
            {"id": "qwen4-35b", "model_path": "/models/qwen4", "loaded": True,
             "estimated_size": 37 * GIB, "resident_estimated_size": 23 * GIB,
             "actual_size": 22 * GIB, "model_type": "vlm",
             "model_context_length": 1048576, "source_type": "local"},
            {"id": "mlx-community--Qwen4-35B", "model_path": "/models/qwen4", "loaded": False,
             "estimated_size": 37 * GIB, "resident_estimated_size": 37 * GIB,
             "actual_size": None, "model_type": "vlm",
             "model_context_length": 1048576, "source_type": "hf_cache"},
            {"id": "Qwen3.8-27B-4bit", "model_path": "/models/q38", "loaded": False,
             "estimated_size": 16 * GIB, "resident_estimated_size": 16 * GIB,
             "actual_size": None, "model_type": "vlm",
             "model_context_length": 262144, "source_type": "hf_cache"},
            {"id": "bge-small-en", "model_path": "/models/bge", "loaded": False,
             "estimated_size": GIB // 8, "resident_estimated_size": GIB // 8,
             "actual_size": None, "model_type": "embedding",
             "model_context_length": 512, "source_type": "local"},
        ]
        self.plain = ["mlx-community/Qwen3.6-35B-A3B-4bit", "llama-3.2-3B-8bit", "mystery"]

    def _resp(self, status, body):
        return httpx.Response(status, json=body, request=httpx.Request("GET", "http://x"))

    def get(self, url, headers=None, timeout=None, **k):
        self.gets.append(url)
        base = url.split("/v1/")[0]
        if base in self.down:
            raise httpx.ConnectError("refused")
        if url == f"{OMLX}/v1/models":
            return self._resp(200, {"data": [{"id": m["id"], "owned_by": "omlx",
                                              "model_type": m["model_type"],
                                              "max_model_len": m["model_context_length"]}
                                             for m in self.status]})
        if url == f"{OMLX}/v1/models/status":
            return self._resp(200, {"models": self.status})
        if url == f"{PLAIN}/v1/models":
            return self._resp(200, {"data": [{"id": i, "owned_by": "user"} for i in self.plain]})
        if url == f"{PLAIN}/v1/models/status":
            return self._resp(404, {"detail": "Not Found"})
        raise httpx.ConnectError(f"nothing at {url}")

    def post(self, url, json=None, headers=None, timeout=None, **k):
        self.posts.append((url, dict(json or {}), dict(headers or {})))
        base = url.split("/v1/")[0]
        if base in self.down:
            raise httpx.ConnectError("refused")
        if url.endswith("/unload"):
            name = url.split("/v1/models/")[1].rsplit("/", 1)[0]
            for m in self.status:
                if m["id"] == name:
                    m["loaded"] = False
            return self._resp(200 if base == OMLX else 404, {})
        if url.endswith("/v1/embeddings"):
            # Out of order on purpose: `index` is what places a vector.
            vectors = [{"index": i, "embedding": [float(i), 1.0]} for i in range(len(json["input"]))]
            return self._resp(200, {"data": list(reversed(vectors))})
        if url.endswith("/v1/chat/completions"):
            if base in self.strict and any(f in json for f in local.NO_THINK):
                return httpx.Response(422, json={"detail": "extra fields not permitted"},
                                      request=httpx.Request("POST", url))
            return httpx.Response(200, request=httpx.Request("POST", url), json={
                "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6,
                          "cost": 9.99}})
        raise AssertionError(url)


@pytest.fixture
def fake(monkeypatch):
    f = Fake()
    monkeypatch.setattr(httpx, "get", f.get)
    monkeypatch.setattr(httpx, "post", f.post)
    monkeypatch.setattr(local, "_plain", set())
    # The picker's cloud list and Ollama are not what is under test.
    from llm_sidecar import catalogue
    monkeypatch.setattr(catalogue, "openrouter_models", lambda config, force_refresh=False: [])
    monkeypatch.setattr(catalogue, "ollama_models", lambda config: [])
    return f


@pytest.fixture
def cfg():
    return Config(local_servers={"omlx": OMLX, "plain": {"url": PLAIN + "/v1/", "api_key": "sk-local"}},
                  cache_enabled=False, ledger_enabled=False, retry_delays=())


# ── declaring servers ────────────────────────────────────────────────────


def test_a_server_is_a_url_or_a_dict_and_v1_is_optional(cfg):
    by_name = {s.name: s for s in local.servers(cfg)}
    assert by_name["omlx"].url == OMLX and by_name["omlx"].api_key is None
    assert by_name["plain"].url == PLAIN and by_name["plain"].api_key == "sk-local"
    assert by_name["plain"].headers["Authorization"] == "Bearer sk-local"
    assert "Authorization" not in by_name["omlx"].headers


def test_entries_that_are_not_a_name_and_a_url_are_ignored():
    cfg = Config(local_servers={"Bad Name": OMLX, "ok": "ftp://x", "fine": OMLX, "n": 7})
    assert [s.name for s in local.servers(cfg)] == ["fine"]
    assert local.check_entry("a/b", OMLX)            # a slash would break the id
    assert local.check_entry("omlx", "localhost:8000")
    assert local.check_entry("omlx", OMLX) is None


def test_nothing_is_declared_by_default_and_nothing_is_called(fake):
    assert local.servers(Config()) == []
    assert local.models(Config()) == [] and local.models_raw(Config()) == []
    assert fake.gets == []


def test_a_server_on_another_machine_is_not_called_this_machine():
    assert local.Server("a", "http://127.0.0.1:8000").on_this_machine
    assert local.Server("a", "http://localhost:8000").on_this_machine
    assert not local.Server("a", "http://192.168.1.20:8000").on_this_machine


def test_the_model_part_of_an_id_keeps_its_slashes():
    assert local.split("local/plain/mlx-community/Qwen3.6-35B") == ("plain", "mlx-community/Qwen3.6-35B")
    assert local.is_local("local/x/y") and local.is_local("ollama/x")
    assert not local.is_local("qwen/qwen3:free") and not local.is_local(None)
    assert ModelInfo("local/omlx/q", "q").is_local


def test_servers_from_the_environment(monkeypatch):
    from llm_sidecar import config as config_mod
    monkeypatch.setenv("LLM_SIDECAR_LOCAL_SERVERS", f"omlx={OMLX}, mlx = {PLAIN} ,broken")
    assert config_mod.load().local_servers == {"omlx": OMLX, "mlx": PLAIN}


def test_a_config_file_holding_a_server_key_is_owner_only(tmp_path):
    from llm_sidecar import config as config_mod
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"local_servers": {"omlx": {"url": OMLX, "api_key": "k"}}}))
    path.chmod(0o644)
    config_mod._from_file(path)
    assert os.name == "nt" or path.stat().st_mode & 0o077 == 0  # no POSIX modes on Windows


# ── what a server has ────────────────────────────────────────────────────


@pytest.mark.parametrize("name,gib", [
    ("Qwen3.6-35B-A3B-4bit", 35 * 4.5 / 8),       # A3B is active parameters, not size
    ("mlx-community/Qwen3.8-27B-8bit", 27 * 8.5 / 8),
    ("llama-3.2-3b-instruct-q4_k_m", 3 * 4.5 / 8),
    ("gemma-4-31b-it", 31 * 4.5 / 8),              # no quantisation named: assume 4-bit
    ("gpt-oss-20b-MLX-6bit", 20 * 6.5 / 8),
])
def test_size_from_a_name(name, gib):
    assert local.size_from_name(name) == pytest.approx(gib * 1e9, rel=0.01)


@pytest.mark.parametrize("name", ["mystery", "gemma-4-E2B-it", "nomic-embed-text", "v1.5-b"])
def test_a_name_without_a_parameter_count_has_no_size(name):
    assert local.size_from_name(name) == 0


def test_omlx_reports_sizes_context_and_what_is_loaded(fake, cfg):
    rows = {r["name"]: r for r in local.listing(local.server(cfg, "omlx"))}
    q4 = rows["qwen4-35b"]
    # In memory: what it occupies, not what the files add up to.
    assert q4["size_bytes"] == 22 * GIB and q4["size_estimated"] is False and q4["loaded"] is True
    assert q4["context_length"] == 1048576 and q4["kind"] == "chat"
    q38 = rows["Qwen3.8-27B-4bit"]
    assert q38["size_bytes"] == 16 * GIB and q38["size_estimated"] is True and q38["loaded"] is False
    assert rows["bge-small-en"]["kind"] == "embedding"


def test_one_set_of_weights_under_two_ids_is_listed_once(fake, cfg):
    names = [r["name"] for r in local.listing(local.server(cfg, "omlx"))]
    assert "qwen4-35b" in names and "mlx-community--Qwen4-35B" not in names
    # Whichever order the server gives them in.
    fake.status.reverse()
    names = [r["name"] for r in local.listing(local.server(cfg, "omlx"))]
    assert "qwen4-35b" in names and "mlx-community--Qwen4-35B" not in names


def test_a_server_that_lists_ids_only_gets_estimated_sizes(fake, cfg):
    rows = {r["name"]: r for r in local.listing(local.server(cfg, "plain"))}
    big = rows["mlx-community/Qwen3.6-35B-A3B-4bit"]
    assert big["size_estimated"] and big["size_bytes"] > 15 * GIB and big["loaded"] is None
    assert rows["mystery"]["size_bytes"] == 0


def test_chat_models_only_largest_first_embeddings_left_out(fake, cfg):
    ids = [m.id for m in local.models(cfg)]
    assert ids[0] == "local/omlx/qwen4-35b"
    assert "local/plain/mlx-community/Qwen3.6-35B-A3B-4bit" in ids
    assert not any("bge" in i for i in ids)
    assert ids[-1] == "local/plain/mystery"       # size unknown sorts last


def test_a_server_that_is_not_running_is_a_normal_state(fake, cfg):
    fake.down.add(OMLX)
    assert local.listing(local.server(cfg, "omlx")) is None
    assert all(m.id.startswith("local/plain/") for m in local.models(cfg))
    st = {s["name"]: s for s in local.status(cfg)}
    assert st["omlx"]["running"] is False and st["plain"]["running"] is True


# ── calling a model ──────────────────────────────────────────────────────


def test_a_completion_goes_to_the_server_and_costs_nothing(fake, cfg):
    from llm_sidecar import client
    c = client.complete([{"role": "user", "content": "hi"}],
                        "local/plain/mlx-community/Qwen3.6-35B-A3B-4bit", cfg)
    url, payload, headers = fake.posts[-1]
    assert url == f"{PLAIN}/v1/chat/completions"
    assert payload["model"] == "mlx-community/Qwen3.6-35B-A3B-4bit"
    assert headers["Authorization"] == "Bearer sk-local"
    assert c.text == "OK" and c.is_local and c.usage.cost_usd == 0.0


def test_local_thinking_models_are_asked_not_to_think_in_every_dialect(fake, cfg):
    from llm_sidecar import client
    client.complete([{"role": "user", "content": "hi"}], "local/omlx/qwen4-35b", cfg)
    payload = fake.posts[-1][1]
    assert payload["reasoning_effort"] == "none"
    assert payload["enable_thinking"] is False
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}


def test_a_server_set_to_think_is_left_alone(fake):
    from llm_sidecar import client
    cfg = Config(local_servers={"omlx": {"url": OMLX, "thinking": True}}, retry_delays=())
    client.complete([{"role": "user", "content": "hi"}], "local/omlx/qwen4-35b", cfg)
    assert not any(k in fake.posts[-1][1] for k in local.NO_THINK)


def test_a_strict_server_is_retried_without_the_extras_and_remembered(fake, cfg):
    from llm_sidecar import client
    fake.strict.add(PLAIN)
    c = client.complete([{"role": "user", "content": "hi"}], "local/plain/mystery", cfg)
    assert c.text == "OK"
    assert len(fake.posts) == 2 and "enable_thinking" not in fake.posts[1][1]
    client.complete([{"role": "user", "content": "again"}], "local/plain/mystery", cfg)
    assert len(fake.posts) == 3                    # no second refusal to learn from


def test_a_400_about_something_else_does_not_turn_thinking_back_on(cfg, monkeypatch):
    """A prompt that is too long is a 400 too. It is retried once without the
    extras, fails again, and the next call must still send them."""
    from llm_sidecar import client
    monkeypatch.setattr(local, "_plain", set())
    seen = []

    def post(url, **k):
        seen.append(dict(k["json"]))
        return httpx.Response(400, json={"detail": "prompt too long"},
                              request=httpx.Request("POST", url))
    monkeypatch.setattr(httpx, "post", post)
    for _ in range(2):
        with pytest.raises(httpx.HTTPStatusError):
            client.complete([{"role": "user", "content": "hi"}], "local/omlx/qwen4-35b", cfg)
    assert [("enable_thinking" in p) for p in seen] == [True, False, True, False]


def test_an_error_that_is_not_about_the_extras_is_not_retried(fake, cfg, monkeypatch):
    from llm_sidecar import client
    monkeypatch.setattr(httpx, "post", lambda url, **k: httpx.Response(
        500, json={}, request=httpx.Request("POST", url)))
    with pytest.raises(httpx.HTTPStatusError):
        client.complete([{"role": "user", "content": "hi"}], "local/omlx/qwen4-35b", cfg)


def test_a_model_on_an_undeclared_server_says_how_to_add_it(fake, cfg):
    from llm_sidecar import client
    with pytest.raises(SidecarError, match="llm-sidecar local add lmstudio"):
        client.complete([{"role": "user", "content": "hi"}], "local/lmstudio/x", cfg)
    assert fake.posts == []


def test_streaming_from_a_strict_server_starts_over_without_the_extras(cfg, monkeypatch):
    import asyncio

    from llm_sidecar import client
    monkeypatch.setattr(local, "_plain", set())
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        if "enable_thinking" in body:
            return httpx.Response(400, json={"detail": "unknown field"})
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                                        'data: {"choices":[],"usage":{"total_tokens":3}}\n\ndata: [DONE]\n\n')

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return [e async for e in client.stream([{"role": "user", "content": "x"}],
                                                   "local/omlx/qwen4-35b", cfg, client=c)]

    events = asyncio.run(run())
    assert [e["text"] for e in events if e["type"] == "token"] == ["hi"]
    assert len(seen) == 2 and "enable_thinking" not in seen[1] and seen[1]["stream"] is True


# ── choosing a model ─────────────────────────────────────────────────────


def test_without_a_key_local_servers_are_the_candidates(fake, cfg):
    from llm_sidecar import picker
    cand = picker.candidates(cfg, "free", tier="powerful")
    assert cand[0] == "local/omlx/qwen4-35b"
    fast = picker.candidates(cfg, "free", tier="fast")
    assert fast[0] == "local/plain/mystery" and fast[-1] == "local/omlx/qwen4-35b"


def test_ollama_and_server_models_are_ranked_together(fake, cfg, monkeypatch):
    from llm_sidecar import catalogue, picker
    monkeypatch.setattr(catalogue, "ollama_models", lambda config: [
        ModelInfo("ollama/huge:70b", "huge", size_bytes=40 * GIB),
        ModelInfo("ollama/tiny:1b", "tiny", size_bytes=1 * GIB)])
    assert picker.candidates(cfg, "free", tier="powerful")[0] == "ollama/huge:70b"
    fast = picker.candidates(cfg, "free", tier="fast")
    assert fast.index("ollama/tiny:1b") < fast.index("local/omlx/Qwen3.8-27B-4bit")


def test_pick_keeps_server_models_when_there_is_no_cloud_key(fake, cfg):
    from llm_sidecar import picker
    p = picker.pick(cfg, "free", tier="powerful")
    assert p.model_id == "local/omlx/qwen4-35b" and p.model_name == "qwen4-35b (omlx)"
    # The probe asks for the same no-thinking answer the real call will.
    assert fake.posts[0][1]["enable_thinking"] is False
    pool = picker.pick_pool(cfg, "free")
    assert {v.model_id for v in pool.values()} == {"local/omlx/qwen4-35b"}


def test_a_probe_of_a_server_that_is_down_fails_without_raising(fake, cfg):
    from llm_sidecar import picker
    fake.down.add(OMLX)
    ok, why = picker.pretest("local/omlx/qwen4-35b", cfg)
    assert ok is False and "ConnectError" in why
    assert picker.pretest("local/nowhere/x", cfg)[0] is False


# ── memory ───────────────────────────────────────────────────────────────


def test_the_advisor_scores_served_models_and_marks_estimates(fake, cfg, monkeypatch):
    from llm_sidecar import hardware
    monkeypatch.setattr(hardware, "probe", lambda: {"total_ram_gib": 36.0})
    rows = {r["id"]: r for r in hardware.advise(cfg)}
    q4 = rows["local/omlx/qwen4-35b"]
    assert q4["loaded"] and q4["size_estimated"] is False and q4["verdict"] == "tight"
    assert rows["local/omlx/Qwen3.8-27B-4bit"]["verdict"] == "fits"
    assert rows["local/plain/mystery"]["verdict"] == "unknown"
    assert not any("bge" in i for i in rows)


def test_unload_asks_only_servers_that_can_and_keeps_what_is_wanted(fake, cfg):
    fake.status[2]["loaded"] = True                     # Qwen3.8 as well
    assert set(local.loaded(cfg)) == {"local/omlx/qwen4-35b", "local/omlx/Qwen3.8-27B-4bit"}
    dropped = local.unload(cfg, keep="local/omlx/qwen4-35b")
    assert dropped == ["local/omlx/Qwen3.8-27B-4bit"]
    assert fake.posts[-1][0] == f"{OMLX}/v1/models/Qwen3.8-27B-4bit/unload"
    assert local.loaded(cfg) == ["local/omlx/qwen4-35b"]


def test_a_model_id_with_a_slash_is_quoted_in_the_unload_url(fake, monkeypatch):
    cfg = Config(local_servers={"omlx": OMLX})
    monkeypatch.setattr(local, "loaded", lambda config: ["local/omlx/org/model"])
    local.unload(cfg)
    assert fake.posts[-1][0] == f"{OMLX}/v1/models/org%2Fmodel/unload"


# ── embeddings ───────────────────────────────────────────────────────────


def test_an_embedding_model_on_a_server_is_found_and_used(fake, cfg):
    from llm_sidecar import embed
    assert embed.pick_model(cfg) == ("local/omlx/bge-small-en", True)
    e = embed.embed(["a", "b", "c"], cfg)
    url, payload, _ = fake.posts[-1]
    assert url == f"{OMLX}/v1/embeddings" and payload["model"] == "bge-small-en"
    assert [v[0] for v in e.vectors] == [0.0, 1.0, 2.0]     # put back in order
    assert e.model == "local/omlx/bge-small-en" and e.dedicated


def test_a_server_that_says_a_model_embeds_is_believed_whatever_its_name(fake, cfg):
    from llm_sidecar import embed
    fake.status[3]["id"] = "my-vectors"
    assert embed.pick_model(cfg) == ("local/omlx/my-vectors", True)


def test_no_embedding_model_is_still_an_error_not_a_chat_model(fake, cfg):
    from llm_sidecar import embed
    fake.status.pop(3)
    with pytest.raises(SidecarError, match="No embedding model"):
        embed.pick_model(cfg)
    assert embed.pick_model(cfg, allow_chat_model=True) == ("local/omlx/qwen4-35b", False)


# ── llm-sidecar code ─────────────────────────────────────────────────────


@pytest.fixture
def code(monkeypatch, tmp_path):
    from llm_sidecar import code as code_mod
    from llm_sidecar import config as config_mod
    monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(code_mod, "qwen_binary", lambda: "/opt/homebrew/bin/qwen")
    return code_mod


def test_code_on_a_served_model_needs_no_ollama_and_makes_no_copy(fake, cfg, code):
    p = code.prepare(cfg, model="local/omlx/qwen4-35b")
    assert p["variant"] == "qwen4-35b" and p["ollama"] is None and p["context"] == 65536
    assert not any("11434" in u for u in fake.gets) and fake.posts == []
    s = json.loads(open(p["settings"]).read())
    provider = s["modelProviders"]["openai"][0]
    assert provider["baseUrl"] == f"{OMLX}/v1" and provider["id"] == "qwen4-35b"
    assert s["telemetry"] == {"enabled": False}
    assert "reasoning" not in provider["generationConfig"]


SIDECAR = "http://127.0.0.1:4001"


def test_code_goes_through_the_sidecar_when_it_is_running(fake, cfg, code, monkeypatch):
    """Straight to the server it could only use this Mac: no second Mac, no split."""
    monkeypatch.setattr(code, "sidecar_url", lambda config: SIDECAR)
    p = code.prepare(cfg, model="local/omlx/qwen4-35b")
    provider = json.loads(open(p["settings"]).read())["modelProviders"]["openai"][0]
    assert provider["baseUrl"] == f"{SIDECAR}/v1" and provider["id"] == "local/omlx/qwen4-35b"
    assert provider["generationConfig"]["extra_body"]["local_only"] is True


def test_code_through_the_sidecar_does_not_need_this_macs_server(fake, cfg, code, monkeypatch):
    monkeypatch.setattr(code, "sidecar_url", lambda config: SIDECAR)
    fake.down.add(OMLX)
    assert code.prepare(cfg, model="local/omlx/qwen4-35b")["sidecar"] == SIDECAR


def test_code_alt_is_the_second_coding_model(fake, cfg, code):
    cfg.code_model, cfg.code_alt_model = "local/omlx/qwen4-35b", "local/omlx/Qwen3.8-27B-4bit"
    assert code.prepare(cfg, alt=True)["variant"] == "Qwen3.8-27B-4bit"
    assert code.prepare(cfg)["variant"] == "qwen4-35b"


def test_code_alt_can_have_a_context_of_its_own(fake, cfg, code):
    cfg.code_model, cfg.code_alt_model = "local/omlx/qwen4-35b", "local/omlx/Qwen3.8-27B-4bit"
    cfg.code_context, cfg.code_alt_context = 16384, 8192
    assert code.prepare(cfg)["context"] == 16384
    assert code.prepare(cfg, alt=True)["context"] == 8192
    assert code.prepare(cfg, alt=True, context=4096)["context"] == 4096


def test_code_alt_without_a_second_model_says_so(fake, cfg, code):
    cfg.code_model = cfg.models["balanced"] = "local/omlx/qwen4-35b"
    with pytest.raises(code.CodeError, match="code_alt_model"):
        code.prepare(cfg, alt=True)


def test_code_is_told_the_smaller_of_the_context_asked_for_and_the_models(fake, cfg, code):
    fake.status[2]["model_context_length"] = 32768
    assert code.prepare(cfg, model="local/omlx/Qwen3.8-27B-4bit")["context"] == 32768


def test_code_says_what_is_wrong_with_a_served_model(fake, cfg, code):
    with pytest.raises(code.CodeError, match="does not serve a chat model named 'nope'.*qwen4-35b"):
        code.prepare(cfg, model="local/omlx/nope")
    with pytest.raises(code.CodeError, match="does not serve a chat model"):
        code.prepare(cfg, model="local/omlx/bge-small-en")
    with pytest.raises(code.CodeError, match="no local server named 'lm'"):
        code.prepare(cfg, model="local/lm/x")
    fake.down.add(OMLX)
    with pytest.raises(code.CodeError, match="omlx is not running"):
        code.prepare(cfg, model="local/omlx/qwen4-35b")


def test_a_server_key_reaches_the_agent_by_environment_not_the_settings_file(fake, cfg, code):
    p = code.prepare(cfg, model="local/plain/mystery")
    text = open(p["settings"]).read()
    assert "sk-local" not in text
    env = code.child_env({"OPENAI_BASE_URL": "https://elsewhere", "PATH": "/bin"},
                         server_key=p["server"].api_key)
    assert env[code.SERVER_KEY_ENV] == "sk-local" and "OPENAI_BASE_URL" not in env
    assert json.loads(text)["modelProviders"]["openai"][0]["envKey"] == code.SERVER_KEY_ENV


def test_code_thinking_off_is_sent_in_the_agents_settings(fake, cfg, code):
    cfg.code_thinking = False
    p = code.prepare(cfg, model="local/omlx/qwen4-35b")
    gen = json.loads(open(p["settings"]).read())["modelProviders"]["openai"][0]["generationConfig"]
    assert gen["reasoning"] is False and gen["extra_body"]["enable_thinking"] is False


def test_code_without_ollama_points_at_a_served_model(fake, cfg, code):
    with pytest.raises(code.CodeError, match="Ollama is not running.*--model local/omlx/qwen4-35b"):
        code.prepare(cfg)


def test_code_makes_room_by_unloading_other_models_only_when_short(fake, cfg, code, monkeypatch):
    from llm_sidecar import hardware
    monkeypatch.setattr(hardware, "loaded_models", lambda config: set())
    row = {"loaded": False, "size_bytes": 16 * GIB}
    monkeypatch.setattr(hardware, "available_now_gib", lambda: 30.0)
    assert code.make_room_server(cfg, "local/omlx/Qwen3.8-27B-4bit", row) is None
    assert fake.posts == []
    monkeypatch.setattr(hardware, "available_now_gib", lambda: 8.0)
    note = code.make_room_server(cfg, "local/omlx/Qwen3.8-27B-4bit", row)
    assert "unloaded qwen4-35b" in note and "needs about 16 GiB" in note
    guess = code.make_room_server(cfg, "local/omlx/Qwen3.8-27B-4bit", {**row, "size_estimated": True})
    assert "estimates about 16 GiB" in guess and "may still fit" in guess
    assert code.make_room_server(cfg, "local/omlx/qwen4-35b", {"loaded": True, "size_bytes": 1}) is None


# ── finding and managing servers ─────────────────────────────────────────


def test_detect_reads_model_lists_and_sends_no_prompt(fake, monkeypatch):
    monkeypatch.setattr(local, "WELL_KNOWN", (("omlx", 8000), ("mlx", 8080), ("lmstudio", 1234)))
    found = local.detect(Config(local_servers={"mine": "http://localhost:8000"}))
    assert [(f["name"], f["url"], f["configured"]) for f in found] == [
        ("omlx", OMLX, True), ("mlx", PLAIN, False)]
    assert fake.posts == [] and all(u.endswith("/v1/models") for u in fake.gets)


def test_cli_add_list_and_remove(fake, capsys):
    from llm_sidecar import cli
    from llm_sidecar import config as config_mod

    assert cli.main(["local", "add", "omlx", OMLX + "/v1"]) == 0
    out = capsys.readouterr().out
    assert "2 chat model(s)" in out and "local/omlx/qwen4-35b" in out
    assert config_mod.load().local_servers == {"omlx": OMLX}

    assert cli.main(["local", "add", "plain", PLAIN, "--api-key", "sk-local"]) == 0
    assert config_mod.load().local_servers["plain"] == {"url": PLAIN, "api_key": "sk-local"}
    assert os.name == "nt" or config_mod.CONFIG_FILE.stat().st_mode & 0o077 == 0  # no POSIX modes on Windows
    capsys.readouterr()

    assert cli.main(["local"]) == 0
    out = capsys.readouterr().out
    assert "omlx" in out and "loaded" in out and "embedding" in out and "sk-local" not in out

    assert cli.main(["local", "remove", "omlx"]) == 0
    assert "omlx" not in config_mod.load().local_servers
    assert cli.main(["local", "remove", "omlx"]) == 1
    assert cli.main(["local", "add", "Bad/Name", OMLX]) == 1


def test_cli_add_warns_when_the_server_is_another_machine(fake, capsys):
    from llm_sidecar import cli
    assert cli.main(["local", "add", "office", "http://192.168.1.20:8000"]) == 0
    out = capsys.readouterr().out
    assert "nothing answered" in out and "leave it" in out


def test_removing_a_server_says_which_tiers_still_point_at_it(fake, capsys):
    from llm_sidecar import cli
    from llm_sidecar import config as config_mod
    config_mod.save(Config(local_servers={"omlx": OMLX}, models={"powerful": "local/omlx/qwen4-35b"}))
    assert cli.main(["local", "remove", "omlx"]) == 0
    assert "powerful" in capsys.readouterr().out


def test_the_daemon_lists_served_models_and_never_returns_a_server_key(fake, cfg):
    from fastapi.testclient import TestClient

    from llm_sidecar import daemon
    c = TestClient(daemon.create_app(cfg), base_url="http://localhost")
    by_id = {m["id"]: m for m in c.get("/v1/models").json()["data"]}
    assert by_id["local/omlx/qwen4-35b"]["owned_by"] == "omlx"
    assert by_id["local/omlx/qwen4-35b"]["local_server"] is True
    body = c.get("/config").text
    assert "sk-local" not in body and OMLX in body

    r = c.post("/config/local-servers", json={"servers": {"only": PLAIN}})
    assert r.status_code == 200 and r.json()["local_servers"] == ["only"]
    assert c.post("/config/local-servers", json={"servers": {"Bad Name": PLAIN}}).status_code == 400


def test_allowances_show_each_server(fake, cfg):
    from llm_sidecar import accounts
    fake.down.add(PLAIN)
    entries = {e["provider"]: e for e in accounts._local_server_entries(cfg)}
    assert entries["local/omlx"]["state"] == "ok" and "1 in memory" in entries["local/omlx"]["summary"]
    assert entries["local/plain"]["state"] == "off"


def test_local_models_are_probed_one_at_a_time(fake, cfg):
    """A probe loads the model: three at once is three loads."""
    from llm_sidecar import picker
    assert list(picker._waves(["a/1", "a/2", "local/omlx/x", "ollama/y", "a/3", "a/4", "a/5", "a/6"])) == [
        ["a/1", "a/2"], ["local/omlx/x"], ["ollama/y"], ["a/3", "a/4", "a/5"], ["a/6"]]
    picker.pick(cfg, "free", tier="powerful")
    assert len(fake.posts) == 1                     # the first answered; no other was loaded


def test_fast_prefers_a_model_with_few_active_parameters(fake, cfg, monkeypatch):
    from llm_sidecar import catalogue, picker
    monkeypatch.setattr(local, "models", lambda config: [])
    monkeypatch.setattr(catalogue, "ollama_models", lambda config: [
        ModelInfo("local/mlx/Qwen3.6-35B-A3B-4bit", "moe", size_bytes=20 * GIB),
        ModelInfo("local/mlx/Qwen3.8-27B-4bit", "dense", size_bytes=16 * GIB),
        ModelInfo("ollama/llama3.2:1b", "tiny", size_bytes=1 * GIB)])
    assert picker.candidates(cfg, "free", tier="fast") == [
        "ollama/llama3.2:1b", "local/mlx/Qwen3.6-35B-A3B-4bit", "local/mlx/Qwen3.8-27B-4bit"]
    # Size still decides the other tiers.
    assert picker.candidates(cfg, "free", tier="powerful")[0] == "local/mlx/Qwen3.6-35B-A3B-4bit"


def test_a_plain_server_is_not_offered_an_embedding_model_for_chat(fake, cfg):
    fake.plain[:] = ["mlx-community/bge-small-en-v1.5-bf16", "intfloat/e5-base", "llama-3.2-3B-8bit"]
    rows = {r["name"]: r["kind"] for r in local.listing(local.server(cfg, "plain"))}
    assert rows == {"mlx-community/bge-small-en-v1.5-bf16": "embedding",
                    "intfloat/e5-base": "embedding", "llama-3.2-3B-8bit": "chat"}
    assert [m.id for m in local.models(cfg) if "/plain/" in m.id] == ["local/plain/llama-3.2-3B-8bit"]


def test_a_size_measured_while_loaded_is_used_after_the_model_is_unloaded(fake, cfg):
    """oMLX estimated 34 GiB for a model that ran in 22: the estimate said
    too big, the measurement said it fits."""
    srv = local.server(cfg, "omlx")
    assert {r["name"]: r for r in local.listing(srv)}["qwen4-35b"]["size_bytes"] == 22 * GIB
    for m in fake.status:
        if m["id"] == "qwen4-35b":
            m.update(loaded=False, actual_size=None, resident_estimated_size=37 * GIB)
    row = {r["name"]: r for r in local.listing(srv)}["qwen4-35b"]
    assert row["size_bytes"] == 22 * GIB and row["size_estimated"] is False and row["loaded"] is False
    # A model never seen loaded keeps the server's estimate.
    assert {r["name"]: r for r in local.listing(srv)}["Qwen3.8-27B-4bit"]["size_estimated"] is True


def test_llama_cpp_reports_size_and_context_under_meta(fake, cfg, monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda url, **k: httpx.Response(
        200 if url.endswith("/v1/models") else 404, request=httpx.Request("GET", url), json={"data": [
            {"id": "unsloth/Qwen3-1.7B-GGUF:Q4_K_M", "owned_by": "llamacpp",
             "meta": {"n_ctx": 40960, "n_params": 1720574976, "size": 1101457408}}]}))
    (row,) = local.listing(local.server(cfg, "plain"))
    assert row["size_bytes"] == 1101457408 and row["size_estimated"] is False
    assert row["context_length"] == 40960 and row["kind"] == "chat"


def test_a_probe_passes_on_what_the_server_said(fake, cfg, monkeypatch):
    from llm_sidecar import picker
    monkeypatch.setattr(httpx, "post", lambda url, **k: httpx.Response(
        507, request=httpx.Request("POST", url),
        json={"error": {"message": "Model does not fit under the memory ceiling. Close other apps."}}))
    ok, why = picker.pretest("local/omlx/qwen4-35b", cfg)
    assert ok is False and why.startswith("HTTP 507: Model does not fit")


@pytest.mark.parametrize("url", ["http://[", "http://localhost:abc", "http://localhost:99999", "http://localhost:0", "ftp://x"])
def test_a_bad_url_is_refused_in_a_sentence(url, capsys):
    from llm_sidecar import cli
    assert local.check_entry("foo", url)
    assert cli.main(["local", "add", "foo", url]) == 1
    assert "Give the server's URL" in capsys.readouterr().err


def test_numbers_and_files_that_are_not(tmp_path, capsys):
    from llm_sidecar import cli
    from llm_sidecar import config as config_mod
    for bad in ("inf", "nan", "x"):
        assert cli.main(["config", "claude-api-credit", bad]) == 1
    assert "Infinity" not in (config_mod.CONFIG_FILE.read_text(encoding="utf-8") if config_mod.CONFIG_FILE.exists() else "")
    (tmp_path / "b").write_bytes(b"\xff\xfeA\x00")
    assert cli.main(["sum", str(tmp_path / "b")]) == 1
    assert "not UTF-8" in capsys.readouterr().err
