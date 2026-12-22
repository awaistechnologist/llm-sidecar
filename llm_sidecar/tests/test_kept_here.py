"""What reaches the second Mac, a split or the web when it must not, and what
an app is told when an answer goes wrong. Through the doors an app uses:
the library's stream and the daemon."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from llm_sidecar import Sidecar, client, local_only, macs, private, split
from llm_sidecar.daemon import create_app
from llm_sidecar.tests.test_macs import ASK, GIB, MODEL, QWEN, cfg, net, ran  # noqa: F401
from llm_sidecar.tests.test_split import SPLIT, two  # noqa: F401

ALIASES = ["local", "local-alt", "local-code"]
DELTA = b'data: {"choices":[{"delta":{"content":"half"}}]}\n\n'
STOP = b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
DONE = b"data: [DONE]\n\n"


@pytest.fixture
def busy(net):  # noqa: F811
    """This Mac is busy, so anything free to move does."""
    net.here.models["Other-8B"] = {"loaded": False, "size": 5 * GIB}
    net.there.models["Other-8B"] = {"loaded": False, "size": 5 * GIB}
    net.here.active = 1
    return net


def config(**kw):
    return cfg(**kw).__class__(**{**cfg(**kw).__dict__, "code_model": MODEL, "openrouter_api_key": ""})


def app(c=None):
    return TestClient(create_app(c or config()), base_url="http://localhost:4001")


def frames(text):
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]


def collect(gen):
    async def run():
        return [e async for e in gen]
    return asyncio.run(run())


# ── the second Mac ───────────────────────────────────────────────────────


def test_a_request_free_to_move_does(busy):
    collect(Sidecar(config()).stream("hi", model=MODEL))
    assert ran(busy) == (0, 1)


@pytest.mark.parametrize("how", ["argument", "around", *ALIASES])
def test_a_library_stream_stays_here(busy, how):
    sc = Sidecar(config())
    if how == "around":
        with local_only():
            events = sc.stream("secret", model=MODEL)
            collect(events)
    elif how == "argument":
        collect(sc.stream("secret", model=MODEL, local_only=True))
    else:
        collect(sc.stream("secret", model=how))
    assert ran(busy) == (1, 0)


def test_the_rule_does_not_leak_out_of_a_stream(busy):
    async def run():
        seen = []
        async for _ in Sidecar(config()).stream("secret", model=MODEL, local_only=True):
            seen.append(private.active())
        return seen + [private.active()]
    assert not any(asyncio.run(run()))


def test_leaving_a_stream_early_is_clean(busy):
    async def run():
        events = Sidecar(config()).stream("secret", model=MODEL, local_only=True)
        await anext(events)
        await events.aclose()
        assert not private.active()
    asyncio.run(run())
    assert ran(busy) == (1, 0) and not any(macs._in_flight.values())


@pytest.mark.parametrize("name", ALIASES)
@pytest.mark.parametrize("path, body", [
    ("/ops/summarise", {"text": "secret"}),
    ("/ops/classify", {"items": ["secret"], "labels": ["a", "b"]}),
    ("/ops/extract", {"text": "secret", "fields": {"name": "name"}}),
    ("/ops/extract-claims", {"text": "secret"}),
])
def test_a_local_name_keeps_every_operation_here(busy, name, path, body):
    app().post(path, json={"model": name, **body})
    here, there = ran(busy)
    assert here and not there


def test_a_local_name_still_allows_the_search_that_verify_is_for(busy, monkeypatch):
    from llm_sidecar import search
    asked = []
    monkeypatch.setattr(search, "search", lambda *a, **k: asked.append(private.active()) or [])
    r = app().post("/v1/verify", json={"model": "local", "claims": ["x"]})
    assert r.status_code == 200 and ran(busy)[1] == 0
    assert app().post("/v1/verify", json={"model": "local", "claims": ["x"], "local_only": True}).status_code == 400
    assert asked and True not in asked


@pytest.mark.parametrize("path, body", [("/ops/search", {"query": "secret"}),
                                        ("/ops/read-url", {"url": "http://127.0.0.1:1/page"})])
def test_a_search_asked_to_stay_here_is_refused(net, path, body):  # noqa: F811
    r = app().post(path, json={**body, "local_only": True})
    assert r.status_code == 400 and "leave this machine" in r.text


# ── splits ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("status", ["answers", "is silent"])
def test_a_split_never_gets_a_private_chat(two, stream, status):  # noqa: F811
    # Under a name that gives nothing away.
    two.here.rows = lambda: [{"id": "Plain", "loaded": True, "distributed": True, "model_type": "llm"}]
    if status == "is silent":
        two.here.says["/v1/models/status"] = b"oops"
    r = app().post("/v1/chat/completions", json={"model": "local/omlx/Plain", "messages": ASK,
                                                "stream": stream, "local_only": True})
    assert r.status_code == 400 and not two.here.asked


def test_a_server_without_the_status_page_is_trusted(net):  # noqa: F811
    from llm_sidecar import local
    srv = local.server(config(), "omlx")
    net.here.says = {"/v1/models": b'{"data":[{"id":"x","owned_by":"llamacpp"}]}'}
    answer = net.here.answer
    net.here.answer = lambda m, url, b, h: (
        answer(m, url.replace("/v1/models/status", "/nope"), b, h))
    assert split.leaves_this_mac(srv, "x") is False
    # oMLX has one, so without it there is no telling.
    net.here.says = {"/v1/models": b'{"data":[{"id":"x","owned_by":"omlx"}]}'}
    assert split.leaves_this_mac(srv, "x") is None


@pytest.mark.parametrize("path, body", [
    ("/v1/embeddings", {"input": "secret"}), ("/v1/rank", {"query": "secret", "candidates": ["a", "b"]})])
def test_nor_a_private_embedding(two, path, body):  # noqa: F811
    r = app().post(path, json={"model": f"local/omlx/{SPLIT}", "local_only": True, **body})
    assert r.status_code == 400 and "split across two Macs" in r.text


# ── answers that go wrong ────────────────────────────────────────────────


@pytest.mark.parametrize("events", [
    DELTA, DELTA + b'data: {"error":{"message":"lost connection"}}\n\n' + DONE, b"data: not JSON\n\n", b""])
def test_half_an_answer_is_not_passed_off_as_a_whole_one(net, events):  # noqa: F811
    net.here.events = events
    got = frames(app().post("/v1/chat/completions", json={
        "model": MODEL, "messages": ASK, "stream": True, "local_only": True}).text)
    assert got[-1]["error"]["message"]
    with pytest.raises(client.UpstreamError):
        collect(client.stream(ASK, MODEL, config(hosts=["x"])))


def test_an_answer_without_done_or_without_usage_is_whole(net):  # noqa: F811
    for events in (DELTA + STOP, DELTA + STOP + DONE, DELTA + DONE):
        net.here.events = events
        got = frames(app().post("/v1/chat/completions", json={
            "model": MODEL, "messages": ASK, "stream": True, "local_only": True}).text)
        assert "error" not in got[-1]
        assert got[-1]["choices"][0]["finish_reason"] == "stop"
        # No count of tokens, but the receipt is there.
        assert got[-1]["x_sidecar"] == {"cost_usd": 0.0, "local": True, "local_only": True, "streamed": True}


# ── a second Mac that makes no sense ─────────────────────────────────────


@pytest.mark.parametrize("path, said", [
    ("/api/status", b'{"active_requests":"n/a"}'), ("/v1/models", b'{"data":[null]}'),
    ("/v1/models", b'{"data":"x"}'), ("/v1/models/status", b'{"models":[null,{"id":[]}]}'), ("/v1/models", b"[]")])
def test_nonsense_from_the_other_mac_does_not_stop_this_one(busy, path, said):
    busy.there.says[path] = said
    assert client.complete(ASK, MODEL, config()).text == "OK"
    assert sum(ran(busy)) == 1


@pytest.mark.parametrize("said", [b'{"choices":[]}', b"wrong", b'{"error":{"message":"not ready","code":503}}'])
def test_an_answer_that_is_none_is_asked_again_here(busy, said):
    busy.there.says["/v1/chat/completions"] = said
    assert client.complete(ASK, MODEL, config()).text == "OK"
    assert ran(busy) == (1, 1)


def test_nor_is_an_error_before_the_first_word_of_a_stream(busy):
    busy.there.events = b'data: {"error":{"message":"not ready"}}\n\n'
    assert [e for e in collect(client.stream(ASK, MODEL, config())) if e["type"] == "token"]
    assert ran(busy) == (1, 1)


def test_all_thought_and_no_answer_is_not_asked_twice(busy):
    busy.there.says["/v1/chat/completions"] = json.dumps({"choices": [{
        "message": {"content": None, "reasoning_content": "hm"}, "finish_reason": "length"}]}).encode()
    with pytest.raises(client.UpstreamError, match="thinking"):
        client.complete(ASK, MODEL, config())
    assert ran(busy) == (0, 1)


# ── a local name in other places ─────────────────────────────────────────


@pytest.fixture
def cloud(net, monkeypatch):  # noqa: F811
    """A cloud key is set, and nothing may be sent with it."""
    real = net.post

    def post(url, **k):
        assert "openrouter" not in url, "sent to the cloud"
        return real(url, **k)
    import httpx
    monkeypatch.setattr(httpx, "post", post)
    net.here.models["Other-8B"] = {"loaded": False, "size": 5 * GIB}
    net.here.active = 1
    return net


@pytest.mark.parametrize("name", ALIASES)
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("by", ["tier", "default", "fields"])
def test_a_tier_pinned_to_a_local_name_is_that_name(cloud, name, stream, by):
    c = config()
    c.openrouter_api_key, c.models, c.default_tier = "sk-or-x", {"fast": name}, "fast"
    body = {"tier": {"model": "fast"}, "default": {"model": "auto"}, "fields": {"model": "x", "tier": "fast"}}[by]
    r = app(c).post("/v1/chat/completions", json={"messages": ASK, "stream": stream, **body})
    receipt = frames(r.text)[-1]["x_sidecar"] if stream else r.json()["x_sidecar"]
    assert receipt["local"] and receipt["local_only"] and ran(cloud) == (1, 0)


@pytest.mark.parametrize("name", ALIASES)
def test_and_in_the_library_and_the_operations(cloud, name):
    c = config()
    c.openrouter_api_key, c.models, c.default_tier = "sk-or-x", {"fast": name, "balanced": name}, "fast"
    sc = Sidecar(c)
    sc.complete("hi", tier="fast")
    collect(sc.stream("hi"))
    sc.summarise("text")
    app(c).post("/ops/summarise", json={"model": "fast", "text": "t"})
    assert ran(cloud) == (4, 0)


@pytest.mark.parametrize("name", ALIASES)
def test_no_local_name_ever_reaches_a_provider(cloud, name):
    with pytest.raises(private.LocalOnlyError):
        client.complete(ASK, name, config())


@pytest.mark.parametrize("name", ALIASES)
def test_a_local_name_for_embeddings_means_the_local_embedding_model(cloud, monkeypatch, name):
    from llm_sidecar import embed
    c = config()
    c.openrouter_api_key = "sk-or-x"
    cloud.here.models["bge-m3"] = {"loaded": False, "size": GIB}
    sent = []
    monkeypatch.setattr(embed, "pick_model", lambda *a, **k: ("local/omlx/bge-m3", True))
    monkeypatch.setattr(embed, "_local_server", lambda t, m, c: sent.append((m, private.active())) or [[1.0]] * len(t))
    r = app(c).post("/v1/embeddings", json={"model": name, "input": "secret"}).json()
    assert r["model"] == "local/omlx/bge-m3" and r["x_sidecar"]["local_only"] is True
    assert app(c).post("/v1/rank", json={"model": name, "query": "q", "candidates": ["a"]}).status_code == 200
    assert sent == [("local/omlx/bge-m3", True)] * 3
    # A cloud model chosen as the default is refused, not used.
    monkeypatch.setattr(embed, "pick_model", lambda *a, **k: ("openai/embed", True))
    assert app(c).post("/v1/embeddings", json={"model": name, "input": "secret"}).status_code == 400
    # And a name that is no id is not sent anywhere to find out.
    r = app(c).post("/v1/embeddings", json={"model": "text-embedding-3-small", "input": "x"})
    assert r.status_code >= 400 and "full id" in r.text


# ── settings that turn the second Mac off ────────────────────────────────


@pytest.mark.parametrize("model", [MODEL, f"local/omlx/{SPLIT}"])
def test_a_split_in_memory_follows_the_cable_only_setting(two, model):  # noqa: F811
    from llm_sidecar.tests.test_macs import WIFI_IP
    two.here.loaded = True
    two.links = {WIFI_IP: macs.NETWORK}
    macs.forget()
    if model == MODEL:
        assert client.complete(ASK, model, config()).served_by == ""
        assert SPLIT not in [b["model"] for b in two.here.asked]
    else:
        with pytest.raises(macs.SecondMacError, match="not on the cable"):
            client.complete(ASK, model, config())
        assert not two.here.asked
    assert client.complete(ASK, model, config(network=True)).served_by


def test_and_off(two):  # noqa: F811
    from llm_sidecar.types import SidecarError
    two.here.loaded = True
    with pytest.raises(SidecarError, match="turned off"):
        client.complete(ASK, f"local/omlx/{SPLIT}", config(use="off"))
    client.complete(ASK, MODEL, config(use="off"))
    assert [b["model"] for b in two.here.asked] == [f"mlx-community--{QWEN}"]


def test_a_split_set_up_elsewhere_with_less_room_is_not_overfilled(two):  # noqa: F811
    two.here.loaded, two.here.context = True, 4096
    long = [{"role": "user", "content": "a" * 13500}]
    assert client.complete(long, MODEL, config(), max_tokens=1000).served_by == ""
    assert two.here.asked[-1]["model"] != SPLIT


def test_a_benchmark_does_not_measure_two_macs(two):  # noqa: F811
    from llm_sidecar import bench
    assert "two Macs" in bench.run_one(f"local/omlx/{SPLIT}", config(), quick=True)["error"]
    assert not two.here.asked


# ── which model, and who wrote it ────────────────────────────────────────


def test_another_publishers_model_of_the_same_name_is_not_it(net):  # noqa: F811
    net.here.models = {"org1--Atlas-8B": {"loaded": False, "size": GIB}}
    net.there.models = {"org2--Atlas-8B": {"loaded": False, "size": GIB}}
    net.here.active = 1
    client.complete(ASK, "local/omlx/org1--Atlas-8B", config())
    assert ran(net) == (1, 0)
    net.there.models = {"org1--Atlas-8B": {"loaded": False, "size": GIB}}
    client.complete(ASK, "local/omlx/org1--Atlas-8B", config())
    assert ran(net) == (1, 1)


def test_a_cached_answer_says_who_wrote_it_and_is_not_private(busy, tmp_path, monkeypatch):
    c = config()
    c.cache_enabled = True
    sc = Sidecar(c)
    assert sc.complete("cache", model=MODEL, temperature=0).served_by == "mac2"
    again = sc.complete("cache", model=MODEL, temperature=0)
    assert again.cached and again.served_by == "mac2"
    mine = sc.complete("cache", model=MODEL, temperature=0, local_only=True)
    assert not mine.cached and mine.served_by == "" and ran(busy) == (1, 1)
    assert sc.complete("cache", model=MODEL, temperature=0, local_only=True).cached


def test_a_chosen_model_only_there_is_listed(net):  # noqa: F811
    c = config()
    c.chosen_models = ["org/Only-There-4bit"]
    wanted = "local/mac2/Only-There-4bit"
    assert wanted in [m.id for m in Sidecar(c).models()]
    assert wanted in [m["id"] for m in app(c).get("/v1/models").json()["data"]]
    with local_only():
        assert wanted not in [m.id for m in Sidecar(c).models()]


def test_choosing_asks_the_server_it_is_paired_with(net):  # noqa: F811
    from llm_sidecar import choose, local
    c = config(pairs_with="omlx-home")
    c.local_servers = {"omlx-home": c.local_servers["omlx"]}
    there = local.Server("mac2", "http://10.10.0.7:8000", api_key="k")
    got = {macs._tail(o.repo): o.have for o in choose.options(c, there, choose.Budget(30, 30))}
    assert got[QWEN.lower()] == {choose.HERE, choose.THERE}


# ── making room, and commands ────────────────────────────────────────────


def test_making_room_asks_the_other_mac_at_its_address(net, monkeypatch):  # noqa: F811
    from llm_sidecar import cluster
    net.there.models[QWEN]["loaded"] = True
    asked = []
    monkeypatch.setattr(macs, "unload_idle", lambda view: asked.append(view.server.url) or True)
    assert cluster.make_room(config())
    assert "http://10.10.0.7:8000" in asked


@pytest.mark.parametrize("path, said", [("/api/status", b'{"active_requests":"n/a"}'),
                                        ("/v1/models", b'{"data":[null]}')])
@pytest.mark.parametrize("command", [["mac"], ["status"], ["mac", "choose"]])
def test_nonsense_from_the_other_mac_does_not_break_a_command(net, path, said, command, capsys):  # noqa: F811
    from llm_sidecar import cli
    from llm_sidecar import config as config_mod
    config_mod.save(config())
    net.there.says[path] = said
    assert cli.main(command) in (0, 1)
