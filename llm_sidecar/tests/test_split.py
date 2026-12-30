"""One model split across both Macs by oMLX (split.py). Two fake oMLX
servers; the one here also has oMLX's cluster API."""

from __future__ import annotations

import asyncio

import types

import httpx
import pytest

from llm_sidecar import choose, cli, client, local, macs, picker, private, split
from llm_sidecar import config as config_mod
from llm_sidecar.config import Config
from llm_sidecar.images import engine
from llm_sidecar.types import SidecarError
from llm_sidecar.tests.test_macs import ASK, CABLE_IP, GIB, MODEL, QWEN, WIFI_IP, Omlx, cfg, net, ran  # noqa: F401

SPLIT = f"{QWEN}-split"


HOSTS = [{"node_id": "this-mac", "ssh": "127.0.0.1", "ips": ["10.87.43.1"]},
         {"node_id": "mac2", "ssh": "me@other.local", "ips": [CABLE_IP]}]
OVER_WIFI = [HOSTS[0], {**HOSTS[1], "ips": [WIFI_IP]}]


class Clustered(Omlx):
    """This Mac's oMLX, with a split set up on it."""

    def __init__(self, *models):
        super().__init__(*models)
        self.shares = [10 * GIB, 10 * GIB]
        self.set_up = True
        self.cut = True                 # whether another cut would fit
        self.calls: list[tuple] = []
        self.loaded = self.half_gone = False
        self.refuse = None
        self.context = 262144
        self.hosts = HOSTS

    def rows(self):
        return [{"id": SPLIT, "loaded": self.loaded, "model_type": "vlm", "estimated_size": 22 * GIB,
                 "resident_estimated_size": self.shares[0], "actual_size": self.shares[0] if self.loaded else None,
                 "model_path": "/models/" + SPLIT, "distributed": True,
                 "cluster": {"deployment_id": "d1"}}] if self.set_up else []

    def answer(self, method, url, body, headers):
        r = super().answer(method, url, body, headers)
        if r.status_code == 200 and url.endswith("/v1/models"):
            data = r.json()
            data["data"] += [{"id": m["id"]} for m in self.rows()]
            return httpx.Response(200, json=data, request=r.request)
        if r.status_code == 200 and url.endswith("/v1/models/status"):
            data = r.json()
            data["models"] += self.rows()
            return httpx.Response(200, json=data, request=r.request)
        if r.status_code == 200 and url.endswith("/api/status") and self.loaded:
            # As the real one does: this Mac's share is counted.
            data = r.json()
            data["model_memory_used"] = max(self.used, self.shares[0])
            return httpx.Response(200, json=data, request=r.request)
        if r.status_code == 200 and url.endswith("/v1/chat/completions") and self.half_gone:
            data = r.json()
            data["usage"]["prompt_tokens"] = 0
            return httpx.Response(200, json=data, request=r.request)
        return r

    def admin(self, method, path, body):
        self.calls.append((method, path, body))
        if path == "/cluster/deployments" and method == "GET":
            return 200, {"deployments": [{"deployment_id": "d1", "target_context_tokens": self.context, "hosts": self.hosts,
                                          "model": "/models/" + SPLIT,
                                          "assignments": [
                {"node_id": n, "rank": i, "planned_weight_bytes": s}
                for i, (n, s) in enumerate(zip(("this-mac", "mac2"), self.shares))]}] if self.set_up else []}
        if path == "/cluster/replan":
            if self.refuse:
                return self.refuse
            caps = [n["capacity_bytes"] - n["reserve_bytes"] for n in body["nodes"]]
            # 4 GiB of context for 262144 tokens, in proportion.
            if not self.cut or sum(caps) < 20 * GIB + body["target_context_tokens"] * GIB // 65536:
                return 400, {"detail": "no workable split"}
            here = min(caps[0], 10 * GIB)
            if "approved_placement" in body:
                assert body["approved_placement"] == f"sig-{here}"
                self.shares, self.loaded = [here, 20 * GIB - here], True
                self.context = body["target_context_tokens"]
            return 200, {"plan": {"placement_signature": f"sig-{here}"}}
        return 404, {"detail": "Not Found"}


@pytest.fixture
def two(net, monkeypatch):  # noqa: F811
    net.here = Clustered(f"mlx-community--{QWEN}")
    net.unloaded = []

    def request(method, url, json=None, headers=None, timeout=None, **k):
        mac = net._mac(url)
        if not mac.up:
            raise httpx.ConnectError("refused")
        status, data = mac.admin(method, url.split("/admin/api")[1], json) \
            if isinstance(mac, Clustered) else (404, {})
        return httpx.Response(status, json=data, request=httpx.Request(method, url))
    monkeypatch.setattr(httpx, "request", request)
    post = net.post

    def with_unload(url, **k):
        if url.endswith("/unload"):
            net.unloaded.append(url)
            for m in net._mac(url).models.values():
                m["loaded"] = False
            return httpx.Response(200, json={}, request=httpx.Request("POST", url))
        return post(url, **k)
    monkeypatch.setattr(macs, "post", lambda url, json, headers, timeout: with_unload(url, json=json, headers=headers))
    split.forget()
    net.answers = True
    monkeypatch.setattr(split, "_answers", lambda address, port: net.answers)
    yield net
    split.forget()


def tight(n, here=14, there=14):
    """What each Mac has for a model now, in GiB. Qwen4 needs 22."""
    n.here.ceiling, n.there.ceiling = here * GIB, there * GIB


def where(n):
    return [b["model"] for b in n.here.asked], [b["model"] for b in n.there.asked]


# ── when ─────────────────────────────────────────────────────────────────


def test_whole_when_either_mac_has_room(two):
    client.complete(ASK, MODEL, cfg())
    assert where(two) == ([f"mlx-community--{QWEN}"], [])
    tight(two, here=14, there=28)
    assert client.complete(ASK, MODEL, cfg()).served_by == "mac2"
    assert where(two)[1] == [QWEN]


def test_split_when_neither_has_room_for_all_of_it(two):
    tight(two)
    done = client.complete(ASK, MODEL, cfg())
    assert where(two) == ([SPLIT], [])
    assert done.served_by == "this Mac + mac2" and done.model == MODEL
    assert two.here.loaded and two.here.shares == [10 * GIB, 10 * GIB]
    client.complete(ASK, MODEL, cfg())
    # Shown, approved, and then left alone.
    assert [b["target_context_tokens"] for _, p, b in two.here.calls if p == "/cluster/replan"] \
        == [262144, 262144]


LONG = [{"role": "user", "content": "word " * 30_000}]          # about 50k tokens
PICTURE = [{"role": "user", "content": [{"type": "text", "text": "what is this"},
                                        {"type": "image_url", "image_url": {"url": "data:,"}}]}]


def test_room_is_reserved_for_the_longest_conversation_that_fits(two):
    tight(two, here=13, there=13)
    client.complete(ASK, MODEL, cfg())
    assert two.here.context == 131072 and where(two) == ([SPLIT], [])


def test_a_prompt_longer_than_the_split_holds_never_goes_to_it(two):
    """It would lose the beginning of the prompt without a word."""
    two.here.loaded, two.here.context = True, 32768
    client.complete(ASK, MODEL, cfg())
    client.complete(LONG, MODEL, cfg())
    assert where(two)[0] == [SPLIT, f"mlx-community--{QWEN}"]
    with pytest.raises(SidecarError, match="holds 32768 tokens"):
        client.complete(LONG, f"local/omlx/{SPLIT}", cfg())

    async def run():
        return [e async for e in client.stream(LONG, MODEL, cfg())]
    asyncio.run(run())
    assert where(two)[0][-1] == f"mlx-community--{QWEN}"
    # The answer needs room as well.
    client.complete(ASK, MODEL, cfg(), max_tokens=40_000)
    assert where(two)[0][-1] == f"mlx-community--{QWEN}"


def test_a_long_prompt_does_not_stop_the_next_short_one(two):
    tight(two, here=12.5, there=12.5)
    two.there.ceiling = two.here.ceiling = int(12.5 * GIB)
    client.complete([{"role": "user", "content": "word " * 200_000}], MODEL, cfg())
    assert where(two)[0] == [f"mlx-community--{QWEN}"]
    client.complete(ASK, MODEL, cfg())
    assert where(two)[0][-1] == SPLIT


def test_pictures_do_not_go_to_a_split(two):
    tight(two)
    client.complete(PICTURE, MODEL, cfg())
    assert where(two)[0] == [f"mlx-community--{QWEN}"]
    with pytest.raises(SidecarError, match="no images"):
        client.complete(PICTURE, f"local/omlx/{SPLIT}", cfg())


def test_the_size_of_a_request():
    assert split.tokens(ASK) < 40
    assert split.tokens(ASK, 1000) > 1000
    assert split.tokens([{"role": "user", "content": "漢" * 3000}]) >= 3000
    assert split.tokens(ASK, 0, {"tools": [{"x": "y" * 3000}]}) > 1000
    assert split.tokens([{"role": "assistant", "content": None}, {"role": "user", "content": [
        {"type": "text", "text": "hi"}]}]) is not None
    assert split.contexts(40_000, 0) == [32768, 16384, 8192]
    assert split.contexts(4096, 0) == [8192] and split.contexts(None, 100_000) == [262144, 131072]


def test_a_stream_is_split_too(two):
    tight(two)

    async def run():
        return [e async for e in client.stream(ASK, MODEL, cfg())]
    assert asyncio.run(run())[0]["text"] == "O"
    assert where(two) == ([SPLIT], [])


def test_the_probe_counts_the_split(two):
    tight(two)
    assert picker.pretest(MODEL, cfg()) == (True, None)
    assert where(two) == ([SPLIT], [])


@pytest.mark.parametrize("model", [MODEL, f"local/omlx/{SPLIT}"])
def test_thinking_is_turned_off_in_words_a_split_takes(two, model):
    """oMLX maps reasoning_effort "none" to the model's own words only for a
    model it runs whole; split, Qwen4 refuses it."""
    tight(two)
    client.complete(ASK, model, cfg())
    sent = two.here.asked[-1]
    assert sent["model"] == SPLIT and sent["enable_thinking"] is False
    assert "reasoning_effort" not in sent
    tight(two, here=28)
    two.here.loaded = False
    client.complete(ASK, MODEL, cfg())
    assert two.here.asked[-1]["reasoning_effort"] == "none"


def test_it_is_cut_again_for_what_is_free_now(two):
    tight(two, here=7, there=20)
    client.complete(ASK, MODEL, cfg())
    assert where(two) == ([SPLIT], [])
    assert two.here.shares == [5 * GIB, 15 * GIB]


def test_not_when_even_the_two_together_have_no_room(two):
    tight(two, here=6, there=6)
    client.complete(ASK, MODEL, cfg())
    # oMLX here decides, as it does without any of this.
    assert where(two) == ([f"mlx-community--{QWEN}"], [])


def test_a_split_that_will_not_start_is_not_tried_on_every_request(two):
    tight(two, here=7, there=20)
    two.here.refuse = (503, {"detail": "ssh failed"})
    for _ in range(3):
        client.complete(ASK, MODEL, cfg())
    assert sum(p == "/cluster/replan" for _, p, _ in two.here.calls) == 1
    assert where(two)[0] == [f"mlx-community--{QWEN}"] * 3
    macs.forget()
    two.here.refuse = None
    client.complete(ASK, MODEL, cfg())
    assert where(two)[0][-1] == SPLIT


def test_once_in_memory_it_is_used_until_it_is_unloaded(two):
    two.here.loaded = True
    client.complete(ASK, MODEL, cfg())
    assert where(two) == ([SPLIT], [])
    two.here.loaded = False
    client.complete(ASK, MODEL, cfg())
    assert where(two)[0][-1] == f"mlx-community--{QWEN}"


@pytest.mark.parametrize("extra, splits", [
    ({"seed": 0}, False), ({"seed": 7}, False), ({"logprobs": True}, False), ({"logit_bias": {"1": -9}}, False),
    ({"reasoning_effort": "medium"}, False), ({"reasoning_effort": "low"}, True),
    ({"seed": None, "logprobs": False}, True), ({"stop": ["x"], "top_p": 0.9}, True)])
def test_a_field_the_split_refuses_keeps_the_request_off_it(two, extra, splits):
    tight(two)
    client.complete(ASK, MODEL, cfg(), extra=extra)
    assert (where(two)[0] == [SPLIT]) is splits
    if splits is False:
        with pytest.raises(SidecarError, match="`seed`"):
            client.complete(ASK, f"local/omlx/{SPLIT}", cfg(), extra=extra)


def test_no_thinking_is_asked_for_in_words_a_split_knows(two):
    tight(two)
    client.complete(ASK, MODEL, cfg(), extra={"reasoning_effort": "none", "chat_template_kwargs": {"x": 1}})
    sent = two.here.asked[-1]
    assert sent["model"] == SPLIT and "reasoning_effort" not in sent
    assert sent["chat_template_kwargs"] == {"x": 1, "enable_thinking": False}


def test_an_answer_cut_off_by_the_other_half_is_an_error(two):
    tight(two)
    two.here.half_gone = True
    with pytest.raises(client.UpstreamError, match="other Mac's half stopped"):
        client.complete(ASK, MODEL, cfg())


@pytest.mark.parametrize("prompt, whole", [(0, False), (9, True)])
def test_a_stream_cut_off_by_the_other_half_never_says_it_finished(two, prompt, whole):
    tight(two)
    two.here.events = (b'data: {"choices":[{"delta":{"content":"1 2"}}]}\n\n'
                       b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                       b'data: {"choices":[],"usage":{"prompt_tokens":%d,"completion_tokens":3}}\n\ndata: [DONE]\n\n' % prompt)
    seen = []

    async def go():
        async for event in client.stream(ASK, MODEL, cfg()):
            seen.append(event["type"])
    if whole:
        asyncio.run(go())
        assert seen == ["token", "finish", "usage"]
    else:
        with pytest.raises(client.UpstreamError, match="other Mac's half stopped"):
            asyncio.run(go())
        assert seen == ["token"]


@pytest.mark.parametrize("ceiling, whole", [(28, False), (31, False), (32, True), (40, True)])
def test_the_whole_model_takes_over_when_it_fits_beside_the_split(two, ceiling, whole):
    two.here.loaded, two.here.ceiling = True, ceiling * GIB
    client.complete(ASK, MODEL, cfg())
    assert where(two) == ([f"mlx-community--{QWEN}" if whole else SPLIT], [])


def test_the_login_is_tried_the_way_omlx_does(monkeypatch):
    ran = []
    monkeypatch.setattr(split.subprocess, "run", lambda argv, **k: ran.append(argv) or types.SimpleNamespace(returncode=0))
    assert split._can_ssh("me@mac2")
    assert "IdentityFile=~/.ssh/omlx_cluster" in ran[0] and "BatchMode=yes" in ran[0] and ran[0][-2:] == ["me@mac2", "true"]


def test_the_whole_model_in_memory_wins_over_the_split_in_memory(two):
    two.here.loaded = True
    two.here.models[f"mlx-community--{QWEN}"]["loaded"] = True
    client.complete(ASK, MODEL, cfg())
    assert where(two)[0] == [f"mlx-community--{QWEN}"]


def test_the_other_mac_makes_room_for_its_share(two):
    tight(two)
    two.there.models["Only-There-4bit"]["loaded"] = True
    client.complete(ASK, MODEL, cfg())
    assert len(two.unloaded) == 1 and CABLE_IP in two.unloaded[0]
    assert where(two) == ([SPLIT], [])


def test_a_busy_mac_keeps_what_it_is_using(two):
    tight(two)
    two.there.models["Only-There-4bit"]["loaded"] = True
    two.there.active, two.there.used = 1, 13 * GIB
    client.complete(ASK, MODEL, cfg())
    assert not two.unloaded and where(two)[0] == [f"mlx-community--{QWEN}"]


def test_without_the_other_mac_there_is_no_split(two):
    tight(two)
    two.links.clear()
    client.complete(ASK, MODEL, cfg())
    assert where(two)[0] == [f"mlx-community--{QWEN}"]


def test_a_failed_split_is_tried_whole_on_the_other_mac(two):
    tight(two)
    two.here.fail = (500, "rank died")
    assert client.complete(ASK, MODEL, cfg()).served_by == "mac2"


# ── overrides ────────────────────────────────────────────────────────────


def test_it_can_be_turned_off(two):
    tight(two)
    client.complete(ASK, MODEL, cfg(split=False))
    assert where(two)[0] == [f"mlx-community--{QWEN}"]


@pytest.mark.parametrize("use", ["manual", "off"])
def test_only_automatic_use_picks_it(two, use):
    tight(two)
    client.complete(ASK, MODEL, cfg(use=use))
    assert where(two)[0] == [f"mlx-community--{QWEN}"]


def test_it_can_be_named(two):
    done = client.complete(ASK, f"local/omlx/{SPLIT}", cfg())
    assert where(two) == ([SPLIT], []) and done.served_by == "this Mac + mac2"


def test_a_model_split_in_omlx_itself_still_runs_whole_where_it_can(two):
    """Set up in oMLX's own window, a split replaces the model on this Mac."""
    two.here.models.clear()
    rows = two.here.rows
    two.here.rows = lambda: [{**r, "id": QWEN} for r in rows()]
    client.complete(ASK, f"local/omlx/{QWEN}", cfg())
    assert where(two) == ([], [QWEN])
    tight(two)
    client.complete(ASK, f"local/omlx/{QWEN}", cfg())
    assert where(two)[0] == [QWEN]


# ── privacy ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("second", [True, False])
def test_local_only_is_never_split(two, second):
    tight(two)
    c = cfg()
    if not second:
        c.second_mac = {}
    with private.local_only():
        client.complete(ASK, MODEL, c)
        assert where(two) == ([f"mlx-community--{QWEN}"], [])
        with pytest.raises(private.LocalOnlyError, match="split across two Macs"):
            client.complete(ASK, f"local/omlx/{SPLIT}", c)

        async def run():
            return [e async for e in client.stream(ASK, f"local/omlx/{SPLIT}", c)]
        with pytest.raises(private.LocalOnlyError):
            asyncio.run(run())
    assert len(two.here.asked) == 1


def memory(n, ceiling=28):
    """Both Macs look as if they have room, and both refuse for memory."""
    n.here.ceiling, n.there.ceiling = ceiling * GIB, ceiling * GIB
    n.there.fail = (507, "does not fit")
    answer = n.here.answer

    def refuse_whole(method, url, body, headers):
        if url.endswith("/v1/chat/completions") and body["model"] != SPLIT:
            n.here.asked.append(body)
            return httpx.Response(507, json={"detail": "does not fit"}, request=httpx.Request(method, url))
        return answer(method, url, body, headers)
    n.here.answer = refuse_whole


def test_a_refusal_for_memory_on_both_goes_to_the_split(two):
    memory(two)
    done = client.complete(ASK, MODEL, cfg())
    assert done.served_by == "this Mac + mac2"
    assert where(two) == ([f"mlx-community--{QWEN}", SPLIT], [QWEN])


def test_a_stream_goes_to_the_split_too(two):
    memory(two)

    async def run():
        return [e async for e in client.stream(ASK, MODEL, cfg())]
    events = asyncio.run(run())
    assert any(e.get("served_by") == "this Mac + mac2" for e in events)


def test_a_local_request_may_be_split_when_the_second_mac_is_local(two):
    memory(two)
    with private.local_only():
        done = client.complete(ASK, MODEL, cfg(local=True))
        assert private.why_not(f"local/omlx/{SPLIT}", cfg(local=True)) is None
    assert done.served_by == "this Mac + mac2"


def test_a_local_request_is_not_split_over_wifi(two):
    two.here.hosts = OVER_WIFI
    two.links[WIFI_IP] = macs.NETWORK
    with private.local_only():
        assert private.why_not(f"local/omlx/{SPLIT}", cfg(local=True, network=True))


def test_an_idle_image_model_gives_way_before_a_split(two, monkeypatch):
    memory(two)
    held = engine._Resident()
    held.model, held.key = object(), "z-image-turbo"
    monkeypatch.setattr(engine, "RESIDENT", held)
    monkeypatch.setattr(engine, "_mx", lambda: None)
    monkeypatch.setattr(client, "IMAGES_SETTLE_S", 0)
    c = cfg()
    c.images_yield = True
    done = client.complete(ASK, MODEL, c)
    # Whole was asked again with the picture model gone, and only then split.
    assert held.model is None and done.served_by == "this Mac + mac2"
    assert where(two)[0] == [f"mlx-community--{QWEN}"] * 2 + [SPLIT]


def test_splitting_turned_off_stays_off(two):
    memory(two)
    with pytest.raises(SidecarError):
        client.complete(ASK, MODEL, cfg(split=False))
    assert SPLIT not in where(two)[0]


# ── listing ──────────────────────────────────────────────────────────────


def test_it_is_offered_once(two):
    ids = [m.id for m in local.models(cfg())]
    assert ids == [MODEL]
    # Alone it is the only way to have the model, so it is listed, at the
    # size of the whole, but not to a request that must stay here.
    two.here.models.clear()
    alone = local.models(cfg())
    assert [(m.id, m.size_bytes) for m in alone] == [(f"local/omlx/{SPLIT}", 22 * GIB)]
    with private.local_only():
        assert local.models(cfg()) == []


# ── setting it up ────────────────────────────────────────────────────────


class Ui:
    mode = "yes"

    def __init__(self, yes=True):
        self.said, self.yes = [], yes

    def say(self, mark, text):
        self.said.append((mark, text))

    def out(self, text):
        self.said.append(("", text))

    def confirm(self, *a):
        return self.yes

    @property
    def text(self):
        return "\n".join(t for _, t in self.said)


@pytest.fixture
def fresh(two, tmp_path, monkeypatch):
    """Both Macs have the model; no split yet."""
    source = tmp_path / "hub" / "snap"
    source.mkdir(parents=True)
    for f in ("config.json", "model.safetensors"):
        (source / f).write_text(f)
    two.source, two.folder = source, tmp_path / "models" / SPLIT
    two.here.set_up = False
    two.plan = {"ready_to_activate": True, "activation": {"go": 1, "hosts": HOSTS}, "plan": {"assignments": [
        {"node_id": "this-mac", "start_layer": 20, "end_layer": 40, "planned_weight_bytes": 10 * GIB}]}}
    two.activated = (200, {})
    base = two.here.admin

    def admin(method, path, body):
        two.here.calls.append((method, path, body))
        if path == "/global-settings":
            return 200, {"model": {"model_dirs": [str(tmp_path / "models")]}}
        if path == "/cluster/autoconfigure":
            return 200, two.plan
        if (method, path) == ("POST", "/cluster/deployments"):
            two.here.set_up = two.activated[0] == 200
            return two.activated
        if method == "DELETE":
            two.here.set_up = False
            return 200, {}
        if path == "/reload" or path.endswith("/settings"):
            return 200, {}
        return base(method, path, body)
    monkeypatch.setattr(two.here, "admin", admin)
    raw = {"id": f"mlx-community--{QWEN}", "model_path": str(source), "config_model_type": "qwen4_moe"}
    monkeypatch.setattr(split, "_raw", lambda srv, wire: dict(raw, model_path="/there" if srv.name == "mac2"
                                                              else str(source)))
    monkeypatch.setattr(split, "_can_ssh", lambda target: True)
    monkeypatch.setattr(split, "_source_address", lambda a: "169.254.1.1")
    return two


def calls(n, path):
    return [b for _, p, b in n.here.calls if p == path]


def test_setting_it_up(fresh):
    ui = Ui()
    assert split.set_up(cfg(), f"mlx-community/{QWEN}", ui, "me@other.local") == 0, ui.text
    assert (fresh.folder / "config.json").is_symlink()
    assert (fresh.folder / "config.json").read_text(encoding="utf-8") == "config.json"
    asked = calls(fresh, "/cluster/autoconfigure")[0]
    assert asked["model_path"] == str(fresh.folder) and asked["path_map"] == {"mac2": "/there"}
    assert [h["ssh"] for h in asked["hosts"]] == ["127.0.0.1", "me@other.local"]
    assert calls(fresh, f"/models/{SPLIT}/settings") == [{"qwen4_ple_ssd_offload": True}]
    assert calls(fresh, "/cluster/deployments")[-1] == {"go": 1, "hosts": HOSTS}


def test_a_split_is_not_set_up_over_wifi_unless_wifi_is_on(fresh):
    fresh.links[WIFI_IP] = macs.NETWORK
    fresh.plan["activation"]["hosts"], fresh.plan["warnings"] = OVER_WIFI, ["The cluster uses Wi-Fi instead."]
    ui = Ui()
    assert split.set_up(cfg(), QWEN, ui) == 1
    assert "would not use the cable" in ui.text and "uses Wi-Fi instead" in ui.text
    assert not fresh.folder.exists() and ("POST", "/cluster/deployments", fresh.plan["activation"]) not in fresh.here.calls
    macs.forget()
    ui = Ui()
    assert split.set_up(cfg(network=True), QWEN, ui) == 0
    assert "uses Wi-Fi instead" in ui.text


@pytest.mark.parametrize("name", ["My cable", "EXO Thunderbolt 3"])
def test_a_self_assigned_address_gets_the_commands_that_fix_it(fresh, monkeypatch, name):
    monkeypatch.setattr(macs, "diagnose", lambda c: {"state": "ready", "address": "169.254.1.2"})
    monkeypatch.setattr(macs, "_run", lambda argv: {
        "route": "  interface: en3\n",
        "networksetup": "(4) Bus 2\n(Hardware Port: Thunderbolt 2, Device: en2)\n\n"
                        f"(5) {name}\n(Hardware Port: Thunderbolt 3, Device: en3)\n"}.get(argv[0], ""))
    ui = Ui()
    assert split.set_up(cfg(), QWEN, ui) == 1
    # EXO's helper resets the entries it made, so an address there does not last.
    entry = "Mac cable" if name.startswith("EXO") else name
    assert f'networksetup -setmanual "{entry}" 10.87.43.1' in ui.text and "10.87.43.2" in ui.text
    assert ui.text.count('-createnetworkservice "Mac cable" "Thunderbolt 3" && ') == (2 if entry != name else 0)
    assert not fresh.folder.exists()


@pytest.mark.parametrize("loaded", [True, False])
@pytest.mark.parametrize("wifi", [True, False])
def test_a_split_that_talks_over_wifi_follows_the_wifi_setting(two, loaded, wifi):
    tight(two)
    two.links[WIFI_IP] = macs.NETWORK
    two.here.hosts, two.here.loaded = OVER_WIFI, loaded
    client.complete(ASK, MODEL, cfg(network=wifi))
    assert (where(two)[0] == [SPLIT]) is wifi
    if not wifi:
        with pytest.raises(macs.SecondMacError, match="is not the cable"):
            client.complete(ASK, f"local/omlx/{SPLIT}", cfg())


def test_a_split_whose_other_half_cannot_be_reached_is_not_used(two):
    tight(two)
    two.here.loaded, two.answers = True, False
    client.complete(ASK, MODEL, cfg())
    assert where(two)[0] == [f"mlx-community--{QWEN}"]
    with pytest.raises(macs.SecondMacError, match=f"nothing answers at {CABLE_IP}"):
        client.complete(ASK, f"local/omlx/{SPLIT}", cfg())


def test_answers_means_a_mac_is_there(monkeypatch):
    ends = {"up": None, "refused": ConnectionRefusedError(), "gone": TimeoutError(), "no route": OSError(65, "x")}

    def connect(where, timeout):
        if ends[where[0]]:
            raise ends[where[0]]
        return types.SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(split.socket, "create_connection", connect)
    assert [split._answers(k, 1) for k in ends] == [True, True, False, False]


def test_a_split_that_omlx_lists_as_ordinary_can_be_undone(fresh, monkeypatch):
    assert split.set_up(cfg(), QWEN, Ui()) == 0
    monkeypatch.setattr(fresh.here, "rows", lambda: [])
    ui = Ui()
    assert split.take_down(cfg(), QWEN, ui) == 0 and "no longer split" in ui.text


@pytest.mark.parametrize("problem", ["plan", "start", "no"])
def test_what_does_not_work_leaves_nothing_behind(fresh, problem):
    if problem == "plan":
        fresh.plan = {"ready_to_activate": False, "preflight": "MLX versions differ",
                      "preflight_issues": [{"command": "pip install mlx"}]}
    if problem == "start":
        fresh.activated = (503, {"detail": "readiness check failed"})
    ui = Ui(yes=problem != "no")
    assert split.set_up(cfg(), QWEN, ui) == 1
    assert not fresh.folder.exists() and (fresh.source / "config.json").exists()
    if problem == "plan":
        assert "MLX versions differ" in ui.text and "pip install mlx" in ui.text
    if problem == "start":
        assert "readiness check failed" in ui.text


@pytest.mark.parametrize("plan, said", [
    ({"fabric_blocker": "no subnet", "preflight": "All peers are ready."}, "no subnet"),
    ({"preflight": "All peers are ready.", "staging": {"nodes": [
        {"node_id": "this-mac", "missing_files": 0, "required_files": 4},
        {"node_id": "mac2", "missing_files": 2, "required_files": 7}]}}, "mac2 is missing 2 of its 7 files"),
    ({"preflight": "All peers are ready.", "staging": {"error": "cannot read"}}, "cannot read"),
    ({}, "did not say why"),
])
def test_the_real_reason_is_given(plan, said):
    assert said in split._blocker(plan)


def test_each_missing_piece_is_said(fresh, monkeypatch):
    def said(c=None):
        macs.forget()
        ui = Ui()
        assert split.set_up(c or cfg(), QWEN, ui) == 1
        return ui.text
    monkeypatch.setattr(split, "_can_ssh", lambda t: False)
    assert "SSH" in said()
    fresh.links = {"fe80::1%anri0": macs.CABLE}
    monkeypatch.setattr(macs, "diagnose", lambda c: {"state": "ready", "address": "fe80::1%anri0"})
    assert "manual IPv4 address" in said()
    monkeypatch.setattr(split, "_raw", lambda srv, wire: None if srv.name == "mac2" else {"id": QWEN})
    assert "mac2 does not have" in said()
    monkeypatch.setattr(fresh.here, "admin", lambda *a: (404, {}))
    assert "Distributed Inference" in said()
    assert "both Macs first" in said(Config())


def test_undoing_it(fresh, monkeypatch):
    assert split.set_up(cfg(), QWEN, Ui()) == 0
    rows = fresh.here.rows
    fresh.here.rows = lambda: [{**r, "model_path": str(fresh.folder)} for r in rows()]
    assert split.take_down(cfg(), QWEN, Ui()) == 0
    assert not fresh.folder.exists() and (fresh.source / "model.safetensors").exists()
    assert split.take_down(cfg(), QWEN, Ui()) == 1


def test_only_a_folder_of_links_is_deleted(tmp_path):
    folder = tmp_path / "X-split"
    folder.mkdir()
    (folder / "mine.txt").write_text("keep")
    assert not split.remove_folder(folder) and (folder / "mine.txt").exists()


def test_the_commands(fresh, capsys):
    config_mod.save(cfg())
    assert cli.main(["mac", "split"]) == 1
    assert cli.main(["mac", "split", QWEN, "--yes"]) == 0
    assert "can be split" in capsys.readouterr().out
    assert cli.main(["mac"]) == 0
    assert "split across both" in capsys.readouterr().out
    assert cli.main(["mac", "set", "--split", "off"]) == 0
    assert macs.second(config_mod.load()).split is False


# ── choosing ─────────────────────────────────────────────────────────────


def test_choosing_warns_when_there_is_no_room_today():
    srv = local.Server("omlx", "http://127.0.0.1:8000")
    full, empty = macs.View(srv, ceiling=14 * GIB), macs.View(srv, ceiling=28 * GIB)
    c = choose.Choice("a/b", 20, 22, choose.EITHER)
    assert choose.tight(c, full, empty) == "" and choose.tight(c, None, None) == ""
    assert "14 GiB here and 14 GiB there" in choose.tight(c, full, full)
    # Only the Mac it would be on counts.
    c.where = choose.HERE
    assert choose.tight(c, full, empty)


# ── a split in memory gives way ──────────────────────────────────────────

OTHER = "local/omlx/Only-Here-4bit"


def in_the_way(n, monkeypatch):
    """A split is in memory here, and another model is refused until it goes."""
    n.here.models["Only-Here-4bit"] = dict(n.here.models[f"mlx-community--{QWEN}"], id="Only-Here-4bit")
    n.here.loaded = True
    answer, post = n.here.answer, httpx.post

    def refuse(method, url, body, headers):
        if url.endswith("/v1/chat/completions") and n.here.loaded:
            n.here.asked.append(body)
            return httpx.Response(507, json={"detail": "does not fit"}, request=httpx.Request(method, url))
        return answer(method, url, body, headers)
    n.here.answer = refuse

    def unload(url, **k):
        if url.endswith(f"{SPLIT}/unload"):
            n.unloaded.append(url)
            n.here.loaded = False
            return httpx.Response(200, json={}, request=httpx.Request("POST", url))
        return post(url, **k)
    monkeypatch.setattr(httpx, "post", unload)
    monkeypatch.setattr(client, "IMAGES_SETTLE_S", 0.0)


def test_an_idle_split_gives_way_to_another_model(two, monkeypatch):
    in_the_way(two, monkeypatch)
    client.complete(ASK, OTHER, cfg())
    assert len(two.unloaded) == 1 and where(two)[0] == ["Only-Here-4bit"] * 2


def test_an_idle_split_gives_way_to_a_stream(two, monkeypatch):
    in_the_way(two, monkeypatch)

    async def read():
        return [e async for e in client.stream(ASK, OTHER, cfg())]
    asyncio.run(read())
    assert len(two.unloaded) == 1


def test_a_split_that_is_answering_is_left_alone(two, monkeypatch):
    in_the_way(two, monkeypatch)
    two.here.active = 1
    with pytest.raises(Exception):
        client.complete(ASK, OTHER, cfg())
    assert not two.unloaded


# ── a model with no room for its prompt is loaded again ──────────────────


def stale(n, monkeypatch):
    """This Mac holds the model and refuses every prompt until it is reloaded."""
    name = f"mlx-community--{QWEN}"
    n.here.models[name]["loaded"] = True
    answer, post = n.here.answer, httpx.post

    def refuse(method, url, body, headers):
        if url.endswith("/v1/chat/completions") and n.here.models[name]["loaded"]:
            n.here.asked.append(body)
            return httpx.Response(400, json={"detail": "oMLX prefill memory guard rejected this prompt"},
                                  request=httpx.Request(method, url))
        return answer(method, url, body, headers)
    n.here.answer = refuse

    def unload(url, **k):
        if url.endswith(f"{name}/unload"):
            n.unloaded.append(url)
            n.here.models[name]["loaded"] = False
            return httpx.Response(200, json={}, request=httpx.Request("POST", url))
        return post(url, **k)
    monkeypatch.setattr(httpx, "post", unload)
    monkeypatch.setattr(client, "IMAGES_SETTLE_S", 0.0)
    return name


def test_a_model_refusing_its_prompt_is_loaded_again(two, monkeypatch):
    name = stale(two, monkeypatch)
    client.complete(ASK, MODEL, cfg())
    assert len(two.unloaded) == 1 and set(where(two)[0]) == {name} and not two.there.asked


def test_a_stream_refusing_its_prompt_is_loaded_again(two, monkeypatch):
    stale(two, monkeypatch)

    async def read():
        return [e async for e in client.stream(ASK, MODEL, cfg())]
    asyncio.run(read())
    assert len(two.unloaded) == 1 and not two.there.asked


def test_a_busy_mac_does_not_reload(two, monkeypatch):
    name = stale(two, monkeypatch)
    two.here.active = 1
    client.complete(ASK, MODEL, cfg())
    assert not two.unloaded and two.there.asked


# ── a memory refusal says nothing about the no-think fields ──────────────


def once(n):
    """This Mac refuses one prompt for memory, then answers."""
    answer, left = n.here.answer, [1]

    def refuse(method, url, body, headers):
        if url.endswith("/v1/chat/completions") and left:
            left.pop()
            n.here.asked.append(body)
            return httpx.Response(400, json={"detail": "oMLX prefill memory guard rejected this prompt"},
                                  request=httpx.Request(method, url))
        return answer(method, url, body, headers)
    n.here.answer = refuse


def test_a_memory_refusal_does_not_switch_thinking_back_on(two):
    once(two)
    client.complete(ASK, MODEL, cfg())
    client.complete(ASK, MODEL, cfg())
    assert not local._plain
    assert all(b["enable_thinking"] is False for b in two.here.asked + two.there.asked)


def test_a_memory_refusal_on_a_stream_does_not_either(two):
    once(two)

    async def read():
        return [e async for e in client.stream(ASK, MODEL, cfg())]
    asyncio.run(read())
    asyncio.run(read())
    assert not local._plain
    assert all(b["enable_thinking"] is False for b in two.here.asked + two.there.asked)


# ── a busy second Mac is waited for ──────────────────────────────────────


def busy_for(n, monkeypatch, polls):
    """Both refuse the whole model, and the second Mac is answering another
    request until it has been asked about it `polls` times."""
    memory(n)
    n.there.active, n.there.used = 1, 20 * GIB
    left = [polls]
    admin = n.here.admin

    def no_room_while_busy(method, path, body):
        if path == "/cluster/replan" and n.there.active:
            return 400, {"detail": "do not fit the supplied per-node budgets"}
        return admin(method, path, body)
    n.here.admin = no_room_while_busy

    def sleep(_):
        left[0] -= 1
        if left[0] <= 0:
            n.there.active, n.there.used = 0, 0
    monkeypatch.setattr(macs.time, "sleep", sleep)


def test_a_split_waits_for_the_other_mac_to_finish(two, monkeypatch):
    busy_for(two, monkeypatch, 3)
    client.complete(ASK, MODEL, cfg())
    assert where(two)[0][-1] == SPLIT


def test_a_split_does_not_wait_for_ever(two, monkeypatch):
    busy_for(two, monkeypatch, 10 ** 9)
    monkeypatch.setattr(macs, "BUSY_WAIT_S", 0.0)
    with pytest.raises(Exception):
        client.complete(ASK, MODEL, cfg())
    assert SPLIT not in where(two)[0]
