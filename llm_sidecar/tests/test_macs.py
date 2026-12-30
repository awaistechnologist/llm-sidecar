"""A second Mac running oMLX (macs.py). Two fake oMLX servers, one on
loopback and one at an address on the cable or on Wi-Fi."""

from __future__ import annotations

import asyncio
import json
import socket

import httpx
import pytest

from llm_sidecar import Sidecar, bench, cli, client, local, macs, picker, private
from llm_sidecar import config as config_mod
from llm_sidecar.config import Config
from llm_sidecar.types import SidecarError

GIB = 1024 ** 3
HERE = "http://127.0.0.1:8000"
CABLE_IP, WIFI_IP = "10.10.0.7", "192.168.1.7"
CABLE, WIFI = f"http://{CABLE_IP}:8000", f"http://{WIFI_IP}:8000"
QWEN = "Qwen4-35B-A3B-oQ4e-mtp"
MODEL = f"local/omlx/mlx-community--{QWEN}"
ASK = [{"role": "user", "content": "hi"}]


class Omlx:
    def __init__(self, *models, key=None):
        self.models = {m: {"loaded": False, "size": 22 * GIB} for m in models}
        self.key, self.active, self.used, self.ceiling = key, 0, 0, 28 * GIB
        self.up, self.fail, self.break_after = True, None, None
        self.asked: list[dict] = []
        self.says: dict[str, bytes] = {}        # a raw 200 body for a path
        self.events: bytes | None = None        # a raw event stream

    def answer(self, method, url, body, headers):
        req = httpx.Request(method, url)
        if not self.up:
            raise httpx.ConnectError("[Errno 61] Connection refused", request=req)
        if self.key and (headers or {}).get("Authorization") != f"Bearer {self.key}":
            return httpx.Response(401, json={"detail": "bad key"}, request=req)
        path = "/" + url.split("/", 3)[3]
        if path in self.says:
            if body:
                self.asked.append(body)
            return httpx.Response(200, content=self.says[path], request=req)
        if path == "/v1/models":
            data = {"data": [{"id": m, "owned_by": "omlx"} for m in self.models]}
        elif path == "/v1/models/status":
            data = {"models": [{"id": m, "loaded": v["loaded"], "model_type": "vlm",
                                "actual_size": v["size"], "model_path": f"/{url}/{m}"}
                               for m, v in self.models.items()]}
        elif path == "/api/status":
            data = {"active_requests": self.active, "waiting_requests": 0,
                    "model_memory_used": self.used, "model_memory_max": self.ceiling}
        elif path == "/v1/chat/completions":
            self.asked.append(body)
            if isinstance(self.fail, Exception):
                raise self.fail
            if self.fail:
                return httpx.Response(self.fail[0], json={"detail": self.fail[1]}, request=req)
            data = {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        else:
            return httpx.Response(404, json={}, request=req)
        return httpx.Response(200, json=data, request=req)


class Net:
    """Both Macs, and which addresses reach the second."""
    def __init__(self):
        self.here = Omlx(f"mlx-community--{QWEN}")
        self.there = Omlx(QWEN, "Only-There-4bit", key="k")
        self.links = {CABLE_IP: macs.CABLE}

    def _mac(self, url):
        if url.startswith(HERE):
            return self.here
        if url.split("/")[2].split(":")[0] in self.links:
            return self.there
        raise httpx.ConnectError("nothing there")

    def get(self, url, headers=None, timeout=None, **k):
        return self._mac(url).answer("GET", url, None, headers)

    def post(self, url, json=None, headers=None, timeout=None, **k):
        return self._mac(url).answer("POST", url, json, headers)

    def there_post(self, url, json, headers, timeout):
        assert not url.startswith(HERE)
        return self.post(url, json=json, headers=headers)

    def stream_client(self, *a, **k):
        net = self

        def handle(request):
            mac = net._mac(str(request.url))
            r = mac.answer("POST", str(request.url), json.loads(request.content), request.headers and
                           {"Authorization": request.headers.get("authorization")})
            if r.status_code != 200:
                return httpx.Response(r.status_code, content=r.content)
            if mac.events is not None:
                return httpx.Response(200, content=mac.events)
            token = 'data: {"choices":[{"delta":{"content":"O"}}]}\n\n'

            async def body():
                yield token.encode()
                if mac.break_after:
                    raise httpx.ReadError("gone")
                yield b"data: [DONE]\n\n"
            return httpx.Response(200, content=body())
        return REAL_ASYNC(transport=httpx.MockTransport(handle))


REAL_ASYNC = httpx.AsyncClient


@pytest.fixture
def net(monkeypatch):
    n = Net()
    monkeypatch.setattr(httpx, "get", n.get)
    monkeypatch.setattr(httpx, "post", n.post)
    monkeypatch.setattr(httpx, "AsyncClient", n.stream_client)
    monkeypatch.setattr(macs, "async_client", n.stream_client)
    monkeypatch.setattr(macs, "post", n.there_post)
    monkeypatch.setattr(macs, "_resolve", lambda host: list(n.links))
    monkeypatch.setattr(macs, "link_of", lambda a: n.links[a])
    monkeypatch.setattr(macs, "_mac_on_cable", lambda: None)
    monkeypatch.setattr(macs, "_in_flight", {})
    macs.forget()
    yield n
    macs.forget()


def cfg(**second):
    return Config(local_servers={"omlx": HERE}, cache_enabled=False, ledger_enabled=False,
                  retry_delays=(), second_mac={"name": "mac2", "hosts": ["other.local"],
                                               "api_key": "k", **second})


def ran(net):
    return len(net.here.asked), len(net.there.asked)


# ── choosing ─────────────────────────────────────────────────────────────


def test_this_mac_first(net):
    done = client.complete(ASK, MODEL, cfg())
    assert ran(net) == (1, 0) and done.served_by == ""


def test_no_second_mac_costs_nothing(net):
    c = cfg()
    c.second_mac = {}
    assert macs.first(MODEL, c) is None
    client.complete(ASK, MODEL, c)
    assert ran(net) == (1, 0)


@pytest.mark.parametrize("setup", ["busy", "full", "stopped", "missing"])
def test_the_other_mac_when_this_one_is_no_place_for_it(net, setup):
    if setup == "busy":
        net.here.active = 1
    if setup == "full":
        net.here.ceiling = 10 * GIB
    if setup == "stopped":
        net.here.up = False
    if setup == "missing":
        net.here.models.clear()
    done = client.complete(ASK, MODEL, cfg())
    assert ran(net) == (0, 1)
    assert done.served_by == "mac2" and done.model == MODEL
    # The same model under the id it has on that Mac.
    assert net.there.asked[0]["model"] == QWEN
    assert net.there.asked[0]["enable_thinking"] is False


def test_both_busy_stays_here(net):
    net.here.active = net.there.active = 1
    client.complete(ASK, MODEL, cfg())
    assert ran(net) == (1, 0)


def test_an_idle_model_can_be_evicted_so_the_mac_is_not_full(net):
    net.here.used = 20 * GIB
    client.complete(ASK, MODEL, cfg())
    assert ran(net) == (1, 0)


def test_full_on_both_stays_here_for_omlx_to_decide(net):
    net.here.ceiling = net.there.ceiling = 10 * GIB
    client.complete(ASK, MODEL, cfg())
    assert ran(net) == (1, 0)


def test_two_requests_at_once_use_both(net):
    c = cfg()
    one = macs.first(MODEL, c)
    with macs.in_use(one):
        two = macs.first(MODEL, c)
    assert not one.remote and two.remote
    assert not macs.first(MODEL, c).remote       # counted down again


@pytest.mark.parametrize("bad", [["--port", "99999"], ["--port", "-1"], ["--port", "0"]])
def test_a_bad_port_is_refused_and_keeps_what_was_there(net, capsys, bad):
    config_mod.save(cfg())
    assert cli.main(["mac", "set", *bad]) == 1
    assert cli.main(["mac", "add", "other.local", "--api-key", "k", *bad]) == 1
    assert "Not saved" in capsys.readouterr().err
    assert macs.second(config_mod.load()).port == 8000


def test_a_broken_entry_can_be_removed(net):
    c = cfg()
    c.second_mac = {**c.second_mac, "port": 99999}
    config_mod.save(c)
    assert cli.main(["mac", "remove"]) == 0 and config_mod.load().second_mac == {}
    assert cli.main(["mac", "remove"]) == 1


@pytest.mark.parametrize("text", ["[", "http://[", "a:b:c:99999999", "", "http://"])
def test_an_address_that_is_not_one(net, text):
    assert macs.parse_host(text)[0] == "" or macs.parse_host(text)[1] is None
    assert cli.main(["mac", "add", text, "--api-key", "k"]) in (0, 1)


def test_many_at_once_are_shared_out(net):
    from contextlib import ExitStack
    c, went = cfg(), []
    with ExitStack() as running:
        for _ in range(6):
            place = macs.first(MODEL, c)
            running.enter_context(macs.in_use(place))
            went.append(place.remote)
    assert went == [False, True] * 3


# ── the link ─────────────────────────────────────────────────────────────


def test_wifi_is_not_used_unless_allowed(net):
    net.links = {WIFI_IP: macs.NETWORK}
    net.here.active = 1
    client.complete(ASK, MODEL, cfg())
    assert ran(net) == (1, 0)
    macs.forget()
    client.complete(ASK, MODEL, cfg(network=True))
    assert ran(net) == (1, 1)


def test_the_cable_is_tried_before_wifi(net):
    net.links = {WIFI_IP: macs.NETWORK, CABLE_IP: macs.CABLE}
    net.here.active = 1
    assert macs.first(MODEL, cfg(network=True)).server.url == CABLE


@pytest.mark.parametrize("use", ["manual", "off"])
def test_auto_is_a_setting(net, use):
    net.here.up = False
    with pytest.raises(httpx.ConnectError):
        client.complete(ASK, MODEL, cfg(use=use))
    assert ran(net) == (0, 0)


def test_a_model_on_the_second_mac_can_be_named(net):
    done = client.complete(ASK, "local/mac2/Only-There-4bit", cfg(use="manual"))
    assert done.served_by == "mac2" and ran(net) == (0, 1)
    assert net.there.asked[0]["enable_thinking"] is False
    with pytest.raises(SidecarError, match="turned off"):
        client.complete(ASK, "local/mac2/Only-There-4bit", cfg(use="off"))
    with pytest.raises(SidecarError, match="does not have"):
        client.complete(ASK, "local/mac2/nope", cfg())


# ── what must stay here ──────────────────────────────────────────────────


def test_local_only_never_uses_the_second_mac(net):
    net.here.up = False
    c = cfg()
    with private.local_only():
        assert macs.first(MODEL, c) is None
        assert macs.other(MODEL, c, macs.Place(local.server(c, "omlx"), "x")) is None
        with pytest.raises(private.LocalOnlyError):
            macs.first(f"local/mac2/{QWEN}", c)
    for ask in ({"model": "local"}, {"model": MODEL, "local_only": True},
                {"model": f"local/mac2/{QWEN}", "local_only": True}):
        with pytest.raises(Exception):
            Sidecar(c).complete("hi", **ask)
    assert ran(net) == (0, 0)


# ── a second Mac that counts as local ────────────────────────────────────


def test_local_is_off_unless_asked_for(net):
    assert macs.second(cfg()).local is False
    assert macs.second(cfg(local=True)).local is True
    assert macs.second(cfg(local="yes")).local is False


def test_a_local_second_mac_may_answer_local_only(net):
    net.here.up = False
    c = cfg(local=True)
    with private.local_only():
        place = macs.first(MODEL, c)
        assert place is not None and place.remote
        assert private.why_not(f"local/mac2/{QWEN}", c) is None
    net.here.up, net.here.active = True, 1
    done = Sidecar(c).complete("hi", model=MODEL, local_only=True)
    assert done.served_by == "mac2" and ran(net) == (0, 1)


def test_a_local_request_fails_over_when_this_macs_omlx_is_off(net, monkeypatch):
    net.here.up = False
    monkeypatch.setattr(private, "_not_running", lambda srv: True)
    done = Sidecar(cfg(local=True)).complete("hi", model=MODEL, local_only=True)
    assert done.served_by == "mac2" and ran(net) == (0, 1)


def test_an_off_omlx_is_not_covered_unless_the_second_mac_is_local(net, monkeypatch):
    net.here.up = False
    monkeypatch.setattr(private, "_not_running", lambda srv: True)
    with pytest.raises(private.LocalOnlyError):
        Sidecar(cfg()).complete("hi", model=MODEL, local_only=True)
    assert ran(net) == (0, 0)


def test_a_slow_omlx_is_not_the_same_as_an_off_one(net, monkeypatch):
    net.here.up = False         # does not answer, but something may be listening
    monkeypatch.setattr(private, "_not_running", lambda srv: False)
    with pytest.raises(private.LocalOnlyError):
        Sidecar(cfg(local=True)).complete("hi", model=MODEL, local_only=True)
    assert ran(net) == (0, 0)


def test_a_local_second_mac_is_named_in_local_only_requests(net):
    done = Sidecar(cfg(local=True)).complete("hi", model="local/mac2/Only-There-4bit", local_only=True)
    assert done.served_by == "mac2" and ran(net) == (0, 1)


def test_local_only_still_refuses_it_when_not_local(net):
    c = cfg()
    assert private.why_not(f"local/mac2/{QWEN}", c) is not None
    with private.local_only(), pytest.raises(private.LocalOnlyError, match="mac set --local on"):
        macs.first(f"local/mac2/{QWEN}", c)


def test_a_local_second_mac_is_the_cable_only(net):
    net.links = {WIFI_IP: macs.NETWORK}
    net.here.up = False
    c = cfg(local=True, network=True)
    with private.local_only():
        place = macs.first(MODEL, c)
        assert place is None or not place.remote
        with pytest.raises(Exception):
            macs.first(f"local/mac2/{QWEN}", c)
    assert ran(net) == (0, 0)


def test_a_local_second_mac_may_split_over_the_cable_only(net):
    c = cfg(local=True, network=True)
    with private.local_only():
        usable = macs.for_request(macs.second(c))
        assert usable.split is True and usable.network is False
    assert macs.for_request(macs.second(c)).network is True


def test_its_models_are_listed_for_local_only_only_when_local(net):
    with private.local_only():
        assert macs.models(cfg()) == []
        assert any("Only-There" in m.id for m in macs.models(cfg(local=True)))


def test_the_local_name_stays_here_even_when_busy(net):
    net.here.active = 1
    Sidecar(cfg()).complete("hi", model="local")
    assert ran(net) == (1, 0)


def test_benchmarks_measure_this_mac(net):
    net.here.active = 1
    assert "error" not in bench.run_one(MODEL, cfg(), quick=True)
    assert net.here.asked and not net.there.asked


def test_unloading_does_not_reach_across(net):
    assert [s.name for s in local.servers(cfg())] == ["omlx"]
    assert local.server(cfg(), "mac2") is None


# ── falling back ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("fail", [
    (507, "does not fit under the memory ceiling"), (400, "Memory guard: the prompt does not fit"),
    (500, "boom"), httpx.ReadError("gone")])
def test_a_failure_here_is_tried_there(net, fail):
    net.here.fail = fail
    assert client.complete(ASK, MODEL, cfg()).served_by == "mac2"
    # A memory refusal is not mistaken for a refusal of the no-think fields.
    assert ran(net) == (1, 1)


@pytest.mark.parametrize("how", ["complete", "stream", "probe"])
@pytest.mark.parametrize("second", [True, False])
def test_a_model_being_unloaded_is_waited_for(net, monkeypatch, how, second):
    """oMLX refuses with a 409 for the second or two that takes."""
    monkeypatch.setattr(local, "UNLOAD_POLL", 0.0)
    answer, left = net.here.answer, [409, 409]

    def busy(method, url, body, headers):
        if url.endswith("/chat/completions") and left:
            return httpx.Response(left.pop(), json={"detail": "unload is pending"},
                                  request=httpx.Request(method, url))
        return answer(method, url, body, headers)
    monkeypatch.setattr(net.here, "answer", busy)
    c = cfg() if second else Config(local_servers={"omlx": HERE}, cache_enabled=False,
                                    ledger_enabled=False, retry_delays=())
    if how == "complete":
        assert client.complete(ASK, MODEL, c).text == "OK"
    elif how == "probe":
        assert picker.pretest(MODEL, c) == (True, None)
    else:
        async def run():
            return [e async for e in client.stream(ASK, MODEL, c)]
        assert asyncio.run(run())[0]["text"] == "O"
    assert ran(net) == (1, 0) and not left


def test_a_model_that_failed_to_load_is_not_waited_for(net, monkeypatch):
    monkeypatch.setattr(local.time, "sleep", lambda s: pytest.fail("waited"))
    net.here.fail = (409, "unavailable after a previous load failure. Reload models")
    assert client.complete(ASK, MODEL, cfg()).served_by == "mac2"


def test_an_unload_that_never_ends_moves_on(net, monkeypatch):
    monkeypatch.setattr(local, "UNLOAD_WAIT", 0.0)
    net.here.fail = (409, "unload is pending")
    assert client.complete(ASK, MODEL, cfg()).served_by == "mac2"


def test_a_failure_there_comes_back_here(net):
    net.here.active = 1
    net.there.fail = httpx.ReadError("cable pulled")
    done = client.complete(ASK, MODEL, cfg())
    assert done.served_by == "" and ran(net) == (1, 1)


def test_a_bad_request_or_a_slow_answer_is_not_moved(net):
    net.here.fail = httpx.ReadTimeout("slow")
    with pytest.raises(httpx.ReadTimeout):
        client.complete(ASK, MODEL, cfg())
    assert ran(net)[1] == 0
    net.here.fail = (422, "bad field")
    with pytest.raises(httpx.HTTPStatusError):
        client.complete(ASK, MODEL, cfg())
    assert ran(net)[1] == 0


def test_the_error_says_what_happened_on_each(net):
    net.here.fail = (507, "does not fit under the memory ceiling")
    net.there.up = False
    with pytest.raises(macs.SecondMacError) as e:
        client.complete(ASK, MODEL, cfg())
    said = str(e.value)
    assert "does not fit" in said and "oMLX is not answering on port 8000" in said
    assert e.value.status == 507                  # the daemon calls that no_room


def test_both_failing_says_both(net):
    net.here.fail, net.there.fail = (500, "here boom"), (500, "there boom")
    with pytest.raises(macs.SecondMacError, match="This Mac: .*here boom.*mac2: .*there boom"):
        client.complete(ASK, MODEL, cfg())


def test_the_probe_passes_if_either_mac_can(net):
    net.here.fail = (507, "no room")
    assert picker.pretest(MODEL, cfg()) == (True, None)
    net.there.fail = (500, "boom")
    ok, why = picker.pretest(MODEL, cfg())
    assert not ok and "no room" in why and "boom" in why


def collect(c):
    async def go():
        return [e async for e in client.stream(ASK, MODEL, c)]
    return asyncio.run(go())


def test_a_stream_moves_before_the_first_token(net):
    net.here.fail = (507, "no room")
    assert {"type": "token", "text": "O"} in collect(cfg())
    assert ran(net) == (1, 1)
    assert not any(macs._in_flight.values())


def test_a_stream_cut_midway_says_so_and_does_not_repeat(net):
    net.here.active, net.there.break_after = 1, True
    with pytest.raises(macs.SecondMacError, match="disconnected before the reply finished"):
        collect(cfg())
    assert ran(net) == (0, 1)


def sse(*events):
    return "".join(f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n" for e in events).encode()


def says(text):
    return {"choices": [{"delta": {"content": text}}]}


WHY = "Request aborted mid-prefill: process memory limit exceeded (usage 28.3 GB)"
# How oMLX gives up on a prompt it has begun to read: as text, then as an error.
ABORTED = (says(f"\n\n[Error: {WHY}]"), {"error": {"message": f"oMLX memory guard: {WHY}", "code": None}})


def test_out_of_memory_while_reading_moves_to_the_other_mac(net):
    net.here.events = sse(*ABORTED)
    got = collect(cfg())
    assert [e["text"] for e in got if e["type"] == "token"] == ["O"]
    assert ran(net)[1] == 1


def test_out_of_memory_while_reading_on_both_says_so(net):
    net.here.active, net.here.events, net.there.events = 1, sse(*ABORTED), sse(*ABORTED)
    with pytest.raises(macs.SecondMacError) as e:
        collect(cfg())
    assert "disconnected" not in str(e.value)
    assert "mid-prefill" in str(e.value) and macs.TOO_LONG in str(e.value)
    assert e.value.status == 507


def test_out_of_memory_midway_is_not_called_a_disconnect(net):
    net.here.active, net.there.events = 1, sse(says("Half"), *ABORTED)
    with pytest.raises(macs.SecondMacError, match="ran out of memory on mac2") as e:
        collect(cfg())
    assert e.value.status == 507 and ran(net) == (0, 1)


@pytest.mark.parametrize("after", [[], [says(" more")]])
def test_a_reply_that_only_looks_like_an_error_is_kept(net, after):
    net.here.events = sse(says("[Error: 42]"), *after, "[DONE]")
    text = "".join(e["text"] for e in collect(cfg()) if e["type"] == "token")
    assert text == "[Error: 42]" + (" more" if after else "")


# ── saying what is wrong ─────────────────────────────────────────────────


def test_each_problem_has_its_own_message(net, monkeypatch):
    def said(**k):
        macs.forget()
        d = macs.diagnose(cfg(**k))
        return d["state"], d["message"]

    assert said()[0] == "ready"
    assert said(api_key="wrong")[0] == "key"
    net.there.up = False
    state, message = said()
    assert state == "refused" and "--host ::" in message
    net.there.up, net.links = True, {WIFI_IP: macs.NETWORK}
    state, message = said()
    assert state == "not_on_cable" and "--wifi on" in message
    net.links = {}
    assert said()[0] == "away"
    monkeypatch.setattr(macs, "_mac_on_cable", lambda: "MacBook Pro")
    assert "MacBook Pro is connected by Thunderbolt" in said()[1]


def test_an_absent_mac_is_not_looked_for_on_every_request(net, monkeypatch):
    net.links, looks = {}, []
    monkeypatch.setattr(macs, "_resolve", lambda host: looks.append(host) or [])
    net.here.active = 1
    for _ in range(5):
        client.complete(ASK, MODEL, cfg())
    assert len(looks) == 1 and ran(net) == (5, 0)


def test_what_is_on_the_cable(monkeypatch):
    ports = ("Hardware Port: Wi-Fi\nDevice: en0\n\nHardware Port: Thunderbolt 1\nDevice: en1\n")
    usb = "\n\ttype: USB Ethernet\n\tstatus: active\n"
    # en7 is an adapter that leads to a network; macOS lists it.
    ports += "\nHardware Port: USB 10/100/1000 LAN\nDevice: en7\n"
    ifconfig = "en7: flags" + usb + "anri0: flags" + usb + "en0: flags\n\tinet 10.0.0.2\nbridge0: flags\n\tmember: en1 flags=3\nbridge100: flags\n\tmember: vmenet0\n"
    replies = {"networksetup": ports, "ifconfig": ifconfig, "route": "  interface: bridge0\n"}
    monkeypatch.setattr(macs.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(macs, "_run", lambda cmd, *a: replies[cmd[0]])
    macs.forget()
    assert macs._cable_interfaces() == {"en1", "bridge0", "anri0"}
    assert macs.link_of(CABLE_IP) == macs.CABLE
    replies["route"] = "  interface: en0\n"
    assert macs.link_of(WIFI_IP) == macs.NETWORK
    assert macs.link_of("fe80::1%anri0") == macs.CABLE
    assert macs.link_of("fe80::1%en7") == macs.NETWORK
    macs.forget()


def test_a_usb_cable_has_only_an_ipv6_address(monkeypatch):
    def lookup(host, port, family, kind):
        if family == socket.AF_INET:
            raise socket.gaierror(8, "not known")
        return [(family, kind, 0, "", ("fe80::1", 0, 0, 33)), (family, kind, 0, "", ("2001:db8::1", 0, 0, 0))]
    monkeypatch.setattr(macs.socket, "getaddrinfo", lookup)
    monkeypatch.setattr(macs.socket, "if_indextoname", lambda i: "anri0")
    assert macs._resolve("other.local") == ["fe80::1%anri0"]
    url = macs._server(macs.second(cfg()), "fe80::1%anri0").url
    assert url == "http://[fe80::1%anri0]:8000" and httpx.URL(url).host == "fe80::1%anri0"


# ── settings ─────────────────────────────────────────────────────────────


def test_broken_settings_are_ignored():
    for bad in ({"hosts": []}, {"hosts": ["a"], "port": "x"}, {"hosts": ["a"], "name": "No Way"}):
        assert macs.second(Config(second_mac=bad)) is None
    assert macs.second(Config(second_mac={"hosts": ["a"], "use": "typo"})).use == "off"
    # Only a real true allows the network: "false" is a true string.
    assert macs.second(Config(second_mac={"hosts": ["a"], "network": "false"})).network is False


def test_the_command(net, capsys):
    config_mod.save(Config(local_servers={"omlx": HERE}))
    assert cli.main(["mac"]) == 0 and "No second Mac" in capsys.readouterr().out
    assert cli.main(["mac", "add", "http://other.local:8000", "--api-key", "k"]) == 0
    out = capsys.readouterr().out
    assert "mac2 is ready, over the cable" in out and "on both Macs" in out
    assert "local/mac2/Only-There-4bit" in out
    assert cli.main(["mac", "set", "--wifi", "on"]) == 0
    assert "unencrypted" in capsys.readouterr().out
    saved = config_mod.load().second_mac
    assert saved["network"] is True and saved["api_key"] == "k" and saved["pairs_with"] == "omlx"
    assert cli.main(["mac", "set", "--use", "off"]) == 0
    assert cli.main(["mac", "remove"]) == 0 and config_mod.load().second_mac == {}
    assert cli.main(["mac", "add", "x.local", "--name", "omlx", "--api-key", "k"]) == 1


def test_the_daemon(net):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from llm_sidecar.daemon import create_app
    c = cfg()
    c.second_mac = {}
    http = TestClient(create_app(c), base_url="http://localhost")
    assert http.post("/config/second-mac", json={"second_mac": cfg().second_mac}).json()["second_mac"] == "mac2"
    assert "k" not in http.get("/config").json()["second_mac"].values()
    assert http.get("/app/api/engines").json()["second_mac"] == "mac2"
    net.here.up = False
    r = http.post("/v1/chat/completions", json={"model": MODEL, "messages": ASK}).json()
    assert r["x_sidecar"]["served_by"] == "mac2"
    net.there.fail = (500, "boom")
    assert http.post("/v1/chat/completions", json={"model": MODEL, "messages": ASK}).status_code == 502
