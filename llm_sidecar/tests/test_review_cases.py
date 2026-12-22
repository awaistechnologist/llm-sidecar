"""Cases an independent review of the second-Mac work found open: a promise
that some door did not keep, or a reply that looked better than it was."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from llm_sidecar import Sidecar, bench, cache, cli, client, local, macs, private, split
from llm_sidecar import config as config_mod
from llm_sidecar.config import Config
from llm_sidecar.daemon import _hide_image_key
from llm_sidecar.tests.test_kept_here import DONE, STOP, app, busy, config, frames  # noqa: F401
from llm_sidecar.tests.test_macs import ASK, GIB, MODEL, QWEN, cfg, net, ran  # noqa: F401
from llm_sidecar.tests.test_settings_and_answers import disk, write
from llm_sidecar.tests.test_split import SPLIT, fresh, tight, two, where  # noqa: F401
from llm_sidecar.types import SidecarError

TELL = cli._tell_daemon         # the tests' own replaces it
WHOLE = f"mlx-community--{QWEN}"
HALF = b'data: {"choices":[{"delta":{"content":"half"}}]}\n\n'


def events(model=MODEL, c=None, **kw):
    seen = []

    async def go():
        async for e in client.stream(ASK, model, c or cfg(), **kw):
            seen.append(e)
    try:
        asyncio.run(go())
    except client.UpstreamError as e:
        return seen, str(e)
    except macs.SecondMacError as e:
        return seen, str(e)
    return seen, ""


# ── privacy ──────────────────────────────────────────────────────────────


@pytest.fixture
def mcp(busy, monkeypatch):  # noqa: F811
    from llm_sidecar import mcp_server
    monkeypatch.setattr(mcp_server, "sidecar", lambda: Sidecar(config(), tier=None))

    def call(tool, **args):
        try:
            r = asyncio.run(mcp_server.mcp.call_tool(tool, args))
        except Exception as e:
            return "refused: " + str(e)
        return str(getattr(r, "content", r))
    return call


SENDS = [("delegate", {"prompt": "secret", "model": MODEL}), ("summarise", {"text": "secret"}),
         ("classify", {"items": ["secret"], "labels": ["a", "b"]}), ("extract_claims", {"text": "secret"}),
         ("extract_fields", {"text": "secret", "fields": {"n": "name"}})]


@pytest.mark.parametrize("tool, args", SENDS)
def test_an_mcp_tool_keeps_local_only(busy, mcp, monkeypatch, tool, args):  # noqa: F811
    monkeypatch.setattr(Sidecar, "model_for", lambda *a, **k: MODEL)
    mcp(tool, **args)
    assert ran(busy)[1] == 1                    # free to move, it does
    mcp(tool, **args, local_only=True)
    assert ran(busy)[1] == 1 and ran(busy)[0]


@pytest.mark.parametrize("tool, args", [
    ("search_web", {"query": "secret"}), ("read_url", {"url": "http://127.0.0.1:1/"}),
    ("answer_question", {"question": "secret"}), ("verify_claims", {"claims": ["secret"]}),
    ("fact_check_document", {"text": "secret"})])
def test_an_mcp_tool_that_needs_the_web_refuses_local_only(busy, mcp, monkeypatch, tool, args):  # noqa: F811
    from llm_sidecar.search import ddg, searxng
    out = []
    for engine in (ddg, searxng):
        monkeypatch.setattr(engine, "available", lambda c: True)
        monkeypatch.setattr(engine, "search", lambda *a, **k: out.append(a) or [])
    monkeypatch.setattr(httpx, "get", lambda url, **k: pytest.fail("fetched") if ":1/" in url else busy.here.answer(
        "GET", url, None, k.get("headers")))
    monkeypatch.setattr(Sidecar, "model_for", lambda *a, **k: MODEL)
    if tool == "fact_check_document":
        found = json.dumps({"claims": ["secret is 5"]})
        busy.here.says["/v1/chat/completions"] = json.dumps(
            {"choices": [{"message": {"content": found}, "finish_reason": "stop"}]}).encode()
    said = mcp(tool, **args, local_only=True)
    assert not out and ran(busy)[1] == 0 and ("local_only" in said or "unverified" in said or '"checked": 0' in said), said


@pytest.mark.parametrize("extra", [{"model": "local"}, {"private": True}])
def test_an_mcp_tool_refuses_what_it_does_not_have(busy, mcp, extra):  # noqa: F811
    said = mcp("summarise", text="secret", **extra)
    assert ran(busy) == (0, 0) and next(iter(extra)) in said


@pytest.mark.parametrize("name", ["free", "cheap", "best", "balanced", "local-alt"])
def test_a_budget_that_lands_on_a_local_name_keeps_its_promise(busy, name):  # noqa: F811
    c = config()
    c.models = {"balanced": "local"}
    assert app(c).post("/ops/summarise", json={"model": name, "text": "secret"}).status_code == 200
    here, there = ran(busy)
    assert here and not there


@pytest.mark.parametrize("status", [b'{"models":[]}', b'{"models":[{"id":"Other"}]}'])
def test_a_model_the_status_page_leaves_out_is_not_taken_for_private(two, status):  # noqa: F811
    two.here.says["/v1/models/status"] = status
    r = app().post("/v1/chat/completions", json={"model": MODEL, "messages": ASK, "local_only": True})
    assert r.status_code == 400 and "did not say" in r.text and not two.here.asked


def test_a_key_is_not_handed_to_a_proxy(net, monkeypatch):  # noqa: F811
    seen = []
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.example:3128")
    monkeypatch.setattr(httpx, "get", lambda url, **k: seen.append(k.get("trust_env")) or httpx.Response(
        200, json={"data": []}, request=httpx.Request("GET", url)))
    monkeypatch.setattr(httpx, "post", lambda url, **k: seen.append(k.get("trust_env")) or httpx.Response(
        200, json={}, request=httpx.Request("POST", url)))
    TELL(Config(), "/config/api-key", {"key": "sk-or-secret"})
    local._get(local.server(cfg(), "omlx"), "/v1/models", 1.0)
    assert seen == [False, False]
    seen.clear()
    assert "proxy" in private.why_not(MODEL, cfg()) and not seen      # nothing was asked first


def test_an_answer_stored_before_its_origin_was_is_not_private(net, tmp_path):  # noqa: F811
    c = config()
    c.cache_enabled = True
    sc = Sidecar(c)
    old = {"text": "from somewhere", "model": MODEL, "usage": {}}
    cache.put_completion(c, ASK, MODEL, 1000, 0.0, old)
    assert sc.complete(messages=ASK, model=MODEL, temperature=0.0).cached
    assert not sc.complete(messages=ASK, model=MODEL, temperature=0.0, local_only=True).cached


@pytest.mark.parametrize("query, shown", [
    ("t=SECRET", False), ("%74=SECRET", False), ("a=1&%74=SECRET", False), ("top=SECRET", True)])
def test_the_picture_key_stays_out_of_the_log_however_it_is_spelled(query, shown):
    r = logging.LogRecord("x", 20, "", 0, '%s "%s"', ("ip", f"/app/images/a.png?{query}"), None)
    assert _hide_image_key(r) and ("SECRET" in r.getMessage()) is shown


# ── streams and replies ──────────────────────────────────────────────────


def test_a_data_line_needs_no_space(net):  # noqa: F811
    net.here.events = HALF + HALF.replace(b"data: ", b"data:") + STOP + DONE
    assert [e["text"] for e in events()[0] if e["type"] == "token"] == ["half", "half"]


@pytest.mark.parametrize("junk", [b"data: not JSON\n\n", b"data: [1]\n\n", b'data: {"choices":[null]}\n\n'])
def test_a_piece_that_cannot_be_read_is_not_left_out_in_silence(net, junk):  # noqa: F811
    net.here.events = HALF + junk + STOP + DONE
    seen, error = events()
    assert "could not be read" in error and "finish" not in [e["type"] for e in seen]


def test_an_empty_stream_is_no_answer(net):  # noqa: F811
    net.here.events = DONE
    assert "empty" in events()[1]


@pytest.mark.parametrize("reason", ["length", "tool_calls", "stop"])
def test_a_split_that_counts_no_tokens_still_says_why_it_stopped(two, reason):  # noqa: F811
    tight(two)
    two.here.events = HALF + STOP.replace(b"stop", reason.encode()) + DONE
    seen, error = events()
    assert not error and [(e["type"], e.get("reason")) for e in seen] == [("token", None), ("finish", reason)]
    r = app().post("/v1/chat/completions", json={"model": MODEL, "messages": ASK, "stream": True})
    last = [f for f in frames(r.text) if f.get("x_sidecar")][-1]
    assert last["choices"][0]["finish_reason"] == reason and last["x_sidecar"]["served_by"] == "this Mac + mac2"


@pytest.mark.parametrize("early", [True, False])
def test_a_half_that_died_is_noticed_in_any_order(two, early):  # noqa: F811
    tight(two)
    usage = b'data: {"choices":[],"usage":{"prompt_tokens":0}}\n\n'
    two.here.events = HALF + (usage + STOP if early else STOP + usage) + DONE
    seen, error = events()
    assert "half stopped" in error and [e["type"] for e in seen] == ["token"]


@pytest.mark.parametrize("ending", [STOP + DONE, DONE])
def test_the_mac_that_answered_is_named_without_a_token_count(busy, ending):  # noqa: F811
    busy.there.events = HALF + ending
    r = app().post("/v1/chat/completions", json={"model": MODEL, "messages": ASK, "stream": True})
    assert [f["x_sidecar"]["served_by"] for f in frames(r.text) if f.get("x_sidecar")] == ["mac2"]


@pytest.mark.parametrize("body", [b'{"choices":[null]}', b'{"choices":[{}]}', b'{"choices":{"a":1}}'])
def test_a_reply_without_a_message_is_asked_again_here(busy, body):  # noqa: F811
    busy.there.says["/v1/chat/completions"] = body
    assert client.complete(ASK, MODEL, cfg()).served_by == "" and ran(busy) == (1, 1)


def test_a_timeout_says_so(net, monkeypatch):  # noqa: F811
    async def slow(*a, **k):
        raise httpx.ReadTimeout("")
        yield
    monkeypatch.setattr(client, "stream", slow)
    r = app().post("/v1/chat/completions", json={"model": MODEL, "messages": ASK, "stream": True})
    assert "ReadTimeout" in frames(r.text)[-1]["error"]["message"]


@pytest.mark.parametrize("body, said", [
    ({"messages": [{"role": "user", "content": [{}]}]}, "type"),
    ({"messages": ASK, "chat_template_kwargs": "x"}, "chat_template_kwargs")])
def test_input_that_makes_no_sense_is_refused(net, body, said):  # noqa: F811
    r = app().post("/v1/chat/completions", json={"model": MODEL, **body})
    assert r.status_code == 400 and said in r.text and ran(net) == (0, 0)


# ── splits ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("use", ["manual", "off"])
@pytest.mark.parametrize("extra", [{"seed": 1}, {"logit_bias": {"1": 2}}])
def test_naming_a_split_does_not_lift_its_limits(two, use, extra):  # noqa: F811
    two.here.loaded = True
    c = cfg(use=use)
    for model in (f"local/omlx/{SPLIT}", MODEL):
        if model == MODEL:              # split under the plain name
            two.here.models.clear()
            two.here.rows = lambda: [{"id": WHOLE, "loaded": True, "distributed": True, "model_type": "llm",
                                      "estimated_size": GIB, "cluster": {"deployment_id": "d1"}}]
        with pytest.raises(SidecarError):
            client.complete(ASK, model, c, extra=extra)
    if use == "off":
        with pytest.raises(SidecarError, match="turned off"):
            client.complete(ASK, MODEL, c)
    assert not two.here.asked


def test_a_named_split_still_works_by_hand(two):  # noqa: F811
    two.here.loaded = True
    assert client.complete(ASK, f"local/omlx/{SPLIT}", cfg(use="manual")).served_by == "this Mac + mac2"
    assert client.complete(ASK, MODEL, cfg(use="manual")).served_by == ""


def test_splitting_turned_off_holds_for_any_name(two):  # noqa: F811
    two.here.models.clear()
    two.there.models.clear()
    two.here.rows = lambda: [{"id": WHOLE, "loaded": True, "distributed": True, "model_type": "llm",
                              "estimated_size": GIB, "cluster": {"deployment_id": "d1"}}]
    with pytest.raises(SidecarError, match="splitting is turned off"):
        client.complete(ASK, MODEL, cfg(split=False))


def test_a_split_of_another_publishers_model_is_another_model(two):  # noqa: F811
    tight(two)
    rows = two.here.rows
    two.here.rows = lambda: [dict(r, id=f"someone--{SPLIT}") for r in rows()]
    client.complete(ASK, f"local/omlx/{WHOLE}", cfg())
    assert where(two)[0] == [WHOLE]


def test_a_whole_model_in_memory_there_beats_a_split_in_memory(two):  # noqa: F811
    two.here.loaded = True
    two.there.models[QWEN]["loaded"] = True
    assert client.complete(ASK, MODEL, cfg()).served_by == "mac2"
    two.there.active = 1
    assert client.complete(ASK, MODEL, cfg()).served_by == "this Mac + mac2"


def test_logit_bias_is_passed_on_and_kept_off_a_split(two):  # noqa: F811
    two.here.loaded = True
    app().post("/v1/chat/completions", json={"model": MODEL, "messages": ASK, "logit_bias": {"1": 2}})
    asked = two.here.asked + two.there.asked
    assert asked and all(b["model"] != SPLIT and b["logit_bias"] == {"1": 2} for b in asked)


def test_a_split_that_could_not_be_started_is_not_asked(two):  # noqa: F811
    two.here.refuse = (400, {"detail": "no fit at all"})
    for _ in range(2):
        with pytest.raises(SidecarError, match="no fit at all"):
            client.complete(ASK, f"local/omlx/{SPLIT}", cfg())
    assert not two.here.asked


@pytest.mark.parametrize("odd", [
    {"hosts": [None]}, {"hosts": "x"}, {"target_context_tokens": "n/a"}, {"assignments": [None]}, None])
def test_a_deployment_that_makes_no_sense_is_not_used(two, odd):  # noqa: F811
    two.here.loaded = True
    admin = two.here.admin

    def told(method, path, body):
        status, data = admin(method, path, body)
        if path == "/cluster/deployments" and method == "GET":
            return (503, {}) if odd is None else (200, {"deployments": [None, {**data["deployments"][0], **odd}]})
        return status, data
    two.here.admin = told
    used = odd is not None and "assignments" in odd         # not needed for one in memory
    client.complete(ASK, MODEL, cfg())
    assert (where(two)[0] == [SPLIT]) is used
    if not used:
        with pytest.raises(SidecarError):
            client.complete(ASK, f"local/omlx/{SPLIT}", cfg(), max_tokens=6000)


def test_a_benchmark_leaves_alone_what_may_be_split(two):  # noqa: F811
    two.here.says["/v1/models/status"] = b"oops"
    assert "did not say" in bench.run_one(MODEL, cfg(), quick=True)["error"] and not two.here.asked


@pytest.mark.parametrize("theirs", ["replaced", "before"])
def test_a_link_someone_else_made_is_never_removed(tmp_path, theirs):
    src, folder, other = tmp_path / "src", tmp_path / f"m{split.SUFFIX}", tmp_path / "other"
    src.mkdir()
    (src / "a").write_text("a")
    other.write_text("other")
    if theirs == "replaced":
        assert split.link_folder(src, folder)
        (folder / "a").unlink()
    else:
        folder.mkdir()
    (folder / "a").symlink_to(other)
    assert not split.link_folder(src, folder) and not split.remove_folder(folder)
    assert (folder / "a").resolve() == other.resolve()


def test_setting_up_refuses_a_folder_that_is_taken(fresh):  # noqa: F811
    from llm_sidecar.tests.test_split import Ui
    fresh.folder.mkdir(parents=True)
    (fresh.folder / "mine").write_text("x")
    ui = Ui()
    assert split.set_up(cfg(), QWEN, ui) == 1 and "did not make" in ui.text
    assert [f.name for f in fresh.folder.iterdir()] == ["mine"]


# ── settings ─────────────────────────────────────────────────────────────


def test_three_tiers_set_at_once_are_all_saved():
    a = app(Config())
    for n in range(8):
        want = {t: f"ollama/{t}{n}" for t in ("fast", "balanced", "powerful")}
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda kv: a.post("/config/tier", json={"tier": kv[0], "model": kv[1]}), want.items()))
        assert disk()["models"] == want


def test_setting_one_tier_leaves_the_others_as_they_were(monkeypatch):
    write({"models": {"fast": "ollama/original", "powerful": "ollama/old"}})
    monkeypatch.setenv("LLM_SIDECAR_MODEL_FAST", "ollama/temp")
    c = config_mod.load()
    a = app(c)
    write({"models": {"fast": "ollama/original"}})
    a.post("/config/tier", json={"tier": "balanced", "model": "ollama/new"})
    assert disk()["models"] == {"fast": "ollama/original", "balanced": "ollama/new"}
    assert c.models["fast"] == "ollama/temp"


def test_a_save_does_not_bring_back_a_key_that_was_just_cleared(monkeypatch):
    write({"openrouter_api_key": "sk-or-old"})
    read, cleared, once = config_mod._from_file, threading.Event(), []

    def slow(path):
        data = read(path)
        if threading.current_thread().name == "saver" and not once:
            once.append(1)
            cleared.wait(0.3)
        return data
    monkeypatch.setattr(config_mod, "_from_file", slow)
    t = threading.Thread(target=lambda: config_mod.save(Config()), name="saver")
    t.start()
    config_mod.save(Config(), clear_api_key=True, only=())
    cleared.set()
    t.join()
    assert not disk().get("openrouter_api_key")


def test_a_daemon_that_refuses_a_change_is_reported(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_tell_daemon", TELL)
    monkeypatch.setattr(httpx, "post", lambda url, **k: httpx.Response(
        401, json={"detail": "Invalid or missing token."}, request=httpx.Request("POST", url)))
    assert cli.main(["config", "clear-key"]) == 1
    assert "did not take this" in capsys.readouterr().err


@pytest.mark.parametrize("bad", [{"api_key": ["x"]}, {"pairs_with": 3}])
def test_a_second_mac_with_a_key_that_is_no_text_is_refused(net, bad):  # noqa: F811
    c = cfg()
    r = app(c).post("/config/second-mac", json={"second_mac": {"hosts": ["other.local"], **bad}})
    assert r.status_code == 400 and c.second_mac["api_key"] == "k"


def test_a_server_whose_address_is_a_number_is_ignored():
    write({"local_servers": {"omlx": {"url": 123}}})
    assert local.servers(config_mod.load()) == []


def test_a_second_mac_that_makes_no_sense_prints_no_traceback(net, caplog):  # noqa: F811
    net.there.says["/api/status"] = b'{"active_requests":"n/a"}'
    macs.diagnose(cfg())
    assert caplog.records and not any(r.exc_info for r in caplog.records if r.levelno >= logging.WARNING)
