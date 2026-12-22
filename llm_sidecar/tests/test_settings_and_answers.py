"""Settings that must survive, input that must be refused in a sentence, and
answers that must not claim more than they have."""

from __future__ import annotations

import os
import json
import logging
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from llm_sidecar import Sidecar, answer, changes, cli, macs, split
from llm_sidecar import config as config_mod
from llm_sidecar.config import Config
from llm_sidecar.daemon import _hide_image_key, create_app
from llm_sidecar.tests.test_macs import ASK, MODEL, cfg, net, ran  # noqa: F401
from llm_sidecar.tests.test_split import two  # noqa: F401
from llm_sidecar.types import ClaimVerdict, Completion, Usage


def disk():
    return json.loads(config_mod.CONFIG_FILE.read_text(encoding="utf-8"))


def write(data):
    config_mod.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config_mod.CONFIG_FILE.write_text(json.dumps(data), encoding="utf-8")


def app(c=None):
    return TestClient(create_app(c or Config()), base_url="http://localhost:4001")


# ── settings ─────────────────────────────────────────────────────────────


def test_changing_the_key_reaches_the_running_daemon(monkeypatch, capsys):
    c = Config()
    running = app(c)
    monkeypatch.setattr(cli, "_tell_daemon", lambda _, path, body: running.post(
        path, json=body, headers={"X-Sidecar-Config": str(config_mod.CONFIG_FILE)}).status_code == 200)
    assert cli.main(["config", "key", "sk-or-new-key-1234", "--save"]) == 0
    assert c.openrouter_api_key == disk()["openrouter_api_key"] == "sk-or-new-key-1234"
    assert cli.main(["config", "clear-key"]) == 0
    assert c.openrouter_api_key is None and "openrouter_api_key" not in disk()
    # A daemon that belongs to another settings file is left alone.
    assert running.post("/config/api-key", json={"key": "x"}, headers={"X-Sidecar-Config": "/other"}).status_code == 409


def test_what_the_environment_says_is_not_saved(monkeypatch):
    write({"models": {"powerful": "ollama/pinned", "fast": "ollama/kept"}, "default_budget": "free"})
    monkeypatch.setenv("LLM_SIDECAR_MODEL_FAST", "ollama/temp")
    monkeypatch.setenv("LLM_SIDECAR_TOKEN", "for-this-run")
    assert config_mod.load().models == {"powerful": "ollama/pinned", "fast": "ollama/temp"}
    assert cli.main(["config", "budget", "cheap"]) == 0
    assert cli.main(["config", "tier", "balanced", "ollama/new"]) == 0
    config_mod.save(config_mod.load())
    d = disk()
    assert d["models"] == {"powerful": "ollama/pinned", "fast": "ollama/kept", "balanced": "ollama/new"}
    assert d["default_budget"] == "cheap" and not d.get("daemon_token")


def test_saves_at_the_same_time_all_land():
    c = Config()
    a = app(c)
    with ThreadPoolExecutor(8) as pool:
        done = list(pool.map(lambda i: a.post("/config/budget", json={"budget": ["free", "cheap"][i % 2]}).json(), range(40)))
    assert all(d["persisted"] for d in done)
    assert disk()["default_budget"] in ("free", "cheap")
    assert [p.name for p in config_mod.CONFIG_DIR.iterdir()] == ["config.json"]
    if os.name != "nt":                 # Windows has no POSIX file modes
        assert config_mod.CONFIG_FILE.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("bad", [
    {"local_servers": ["omlx"]}, {"retry_delays": None}, {"retry_delays": ["x"]}, {"second_mac": "mac2"},
    {"models": "broken"}, {"models": {"fast": 3}}, {"daemon_port": "4001"}, {"cache_enabled": "no"},
    {"second_mac": {"hosts": 42}}, {"local_servers": {"omlx": 5}}])
def test_a_setting_of_the_wrong_kind_is_ignored_by_name(bad, caplog, capsys):
    write({**bad, "default_budget": "cheap"})
    c = config_mod.load()
    assert c.default_budget == "cheap"
    assert cli.main(["config", "show"]) == 0
    assert macs.second(c) is None
    if not isinstance(next(iter(bad.values())), dict):
        assert next(iter(bad)) in caplog.text and "config.json" in caplog.text


def test_every_default_is_of_its_own_kind():
    from dataclasses import asdict
    data = json.loads(json.dumps(asdict(Config())))
    assert config_mod._well_formed(data, config_mod.CONFIG_FILE) == data


@pytest.mark.parametrize("path, body", [
    ("/config/second-mac", {"second_mac": {"hosts": 42}}),
    ("/config/second-mac", {"second_mac": {"hosts": ["a"], "name": 5}}),
    ("/config/second-mac", {"second_mac": {"host": "127.0.0.1", "port": 99999}}),
    ("/config/local-servers", {"servers": {"test": 123}}),
    ("/config/local-servers", {"servers": {"test": {"url": 5}}}),
    ("/config/local-servers", {"servers": {"test": "http://["}})])
def test_a_bad_setting_is_refused_and_the_old_one_kept(path, body):
    c = cfg()
    before = dict(c.second_mac), dict(c.local_servers)
    r = app(c).post(path, json=body)
    assert r.status_code == 400 and (c.second_mac, c.local_servers) == before
    assert app(c).post("/config/second-mac", json={"second_mac": {}}).status_code == 200


@pytest.mark.parametrize("key, shown", [("", ""), ("abc", "set"), ("abcd", "set"), ("short-key", "set"),
                                        ("sk-or-v1-0123456789", "…6789")])
def test_a_short_key_is_not_shown(key, shown):
    c = Config(openrouter_api_key=key or None)
    assert app(c).get("/config").json()["key_preview"] == shown == config_mod.mask_key(key)


def test_split_can_be_refused_when_adding_the_mac(net):  # noqa: F811
    assert cli.main(["mac", "add", "other.local", "--api-key", "k", "--split", "off"]) == 0
    assert macs.second(config_mod.load()).split is False


# ── requests ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("content", [[None], 123, {"a": 1}, ["text"], True])
def test_content_that_is_not_content_is_refused(net, content):  # noqa: F811
    r = app(cfg()).post("/v1/chat/completions", json={"model": MODEL, "messages": [{"role": "user", "content": content}]})
    assert r.status_code == 400 and not net.here.asked


def test_an_assistants_empty_content_is_fine(net):  # noqa: F811
    msgs = [*ASK, {"role": "assistant", "content": None, "tool_calls": []}, {"role": "tool", "content": "x"}]
    assert app(cfg()).post("/v1/chat/completions", json={"model": MODEL, "messages": msgs}).status_code == 200


def test_a_token_limit_below_one_is_refused(capsys):
    with pytest.raises(SystemExit):
        cli.main(["ask", "--max-tokens", "-1", "hi"])
    assert "1 or more" in capsys.readouterr().err


def test_a_stream_says_which_mac_answered(net):  # noqa: F811
    net.here.active = 1
    done = b'data: {"choices":[{"delta":{"content":"x"},"finish_reason":"stop"}],"usage":{"total_tokens":2}}\n\ndata: [DONE]\n\n'
    net.here.events = net.there.events = done
    body = {"model": MODEL, "messages": ASK, "stream": True}
    assert '"served_by": "mac2"' in app(cfg()).post("/v1/chat/completions", json=body).text
    assert "served_by" not in app(cfg()).post("/v1/chat/completions", json={**body, "local_only": True}).text


# ── answers ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("said, grounded", [
    ({"answered": True, "sources_used": [1]}, True), ({"answered": "true", "sources_used": 1}, True),
    ({"answered": True}, True), ({"answered": "false", "sources_used": [1]}, False),
    ({"answered": True, "sources_used": [999]}, False), ({"answered": 1, "sources_used": [1]}, False),
    ({"answered": None}, False), ({"answered": True, "sources_used": [1.5]}, False),
    ({"answered": True, "sources_used": [True]}, False), ({"answered": True, "sources_used": ["1"]}, True)])
def test_grounded_takes_a_yes_and_a_real_source(monkeypatch, said, grounded):
    from llm_sidecar import search
    from llm_sidecar.types import SearchResult
    monkeypatch.setattr(search, "search", lambda *a, **k: [SearchResult(title="t", url="http://p", snippet="s")])
    sc = Sidecar(Config())
    monkeypatch.setattr(sc, "complete_json", lambda *a, **k: (
        {"answer": "x", **said}, Completion(text="", model="m", usage=Usage(), latency_s=0)))
    assert answer.answer_question("q", sc.config, sidecar=sc, read_pages=0).grounded is grounded


def test_null_results_are_unknown_not_a_crash(monkeypatch):
    sc = Sidecar(Config())
    monkeypatch.setattr(sc, "complete", lambda *a, **k: Completion(
        text='{"results":[null, 3]}', model="m", usage=Usage(), latency_s=0))
    assert sc.classify(["a"], ["x", "y"]) == [{"item": "a", "label": "unknown"}]
    from llm_sidecar import verify
    monkeypatch.setattr(verify, "gather_all", lambda claims, c: {x: [] for x in claims})
    assert [v.verdict for v in sc.verify(["a"])] == ["unverified"]


@pytest.mark.parametrize("extra", [[], ["--json"]])
def test_verify_fails_on_a_contradiction_in_either_format(monkeypatch, extra):
    monkeypatch.setattr(Sidecar, "verify", lambda *a, **k: [ClaimVerdict(claim="c", verdict="contradicted", note="", sources=[])])
    assert cli.main(["verify", "c", *extra]) == 1


def test_embed_takes_the_documented_override(monkeypatch):
    from llm_sidecar import embed
    asked = []
    monkeypatch.setattr(embed, "pick_model", lambda c, allow_chat_model=False: asked.append(allow_chat_model) or ("ollama/x", True))
    monkeypatch.setattr(embed, "_ollama", lambda *a: [[1.0]])
    Sidecar(Config()).embed(["t"], allow_chat_model=True)
    assert asked == [True]


# ── what changed ─────────────────────────────────────────────────────────


def test_an_action_is_whole_and_none_is_left_out():
    r = changes.since("0.7.0")
    assert r["behind_by"] == len(r["releases"]) + r["not_shown"] > 10
    assert {a["version"] for a in r["action_required"]} >= {"0.16.0", "0.9.0"}
    free = next(a["item"] for a in r["action_required"] if a["version"] == "0.16.0")
    assert free.endswith("ask for local instead.")
    assert not any(a["item"].endswith((" the", ",", " a")) for a in r["action_required"])


def test_the_mcp_server_says_its_version():
    from llm_sidecar import __version__, mcp_server
    given = getattr(mcp_server.mcp, "version", None) or getattr(
        getattr(mcp_server.mcp, "_lowlevel_server", None), "version", None)
    assert given == __version__


# ── logs, folders ────────────────────────────────────────────────────────


def test_the_image_key_is_not_logged():
    r = logging.LogRecord("uvicorn.access", 20, "", 0, '%s - "%s %s HTTP/%s" %d',
                          ("1.1.1.1:5", "GET", "/app/images/a.png?x=1&t=abc123", "1.1", 200), None)
    assert _hide_image_key(r) and "abc123" not in r.getMessage() and "a.png?x=1" in r.getMessage()


def test_a_folder_of_links_someone_else_made_is_left(tmp_path):
    src, mine, theirs = tmp_path / "m", tmp_path / "m-split", tmp_path / "n-split"
    src.mkdir()
    theirs.mkdir()
    (src / "a").write_text("x", encoding="utf-8")
    (theirs / "a").symlink_to(src / "a")
    assert not split.remove_folder(theirs) and (theirs / "a").exists()
    split.link_folder(src, mine)
    (mine / "extra").symlink_to(src / "a")
    assert not split.remove_folder(mine) and (mine / "a").exists()
    (mine / "extra").unlink()
    assert split.remove_folder(mine) and not mine.exists() and (src / "a").exists()


@pytest.mark.parametrize("listed, asked", [("demo", "demo:latest"), ("demo:latest", "demo"), ("demo", "demo")])
def test_an_ollama_cloud_model_is_known_by_either_spelling(monkeypatch, listed, asked):
    from llm_sidecar import catalogue, private
    monkeypatch.setattr(catalogue, "ollama_models_raw", lambda c: [{"name": listed, "remote_host": "ollama.com"}])
    assert "cloud" in private.why_not(f"ollama/{asked}", Config())
