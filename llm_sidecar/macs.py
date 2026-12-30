"""A second Mac running oMLX, used when this one is not the better place.

Two Macs with the same model are two places to run a request whole, which is
faster than splitting it: only the prompt and the reply cross the link. So
the question is mostly "which one", asked per request:

  - here, when the model is in memory here and nothing is running
  - there, when this Mac has no room for it, has more to do than that one,
    or is not running oMLX at all
  - both, each with some of the layers, when neither has room for all of it
    and the model was set up for that (split.py)
  - the one not tried yet, when the first fails before it has answered

The model id does not change: local/omlx/<model> means that model, on
whichever Mac. A model only the other Mac has is never picked by itself, but
can be named: local/<second mac's name>/<model>.

The second Mac is deliberately not one of local.servers(). Code that walks
that list frees memory for images, sizes models against this machine and
restarts oMLX, and none of that may reach across to someone's other laptop.

Like every server it is declared, never guessed: find() reports what answers
on the cable, and nothing is sent there until the user adds it.
"""

from __future__ import annotations

import json
import logging
import platform
import re
import socket
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from urllib.parse import urlparse

import httpx

from . import local, private, split
from .config import Config
from .types import ModelInfo, SidecarError, shorten

logger = logging.getLogger("llm_sidecar.macs")

USES = ("auto", "manual", "off")
DEFAULT_NAME = "mac2"
DEFAULT_PORT = 8000

HERE_TIMEOUT = 2.0
THERE_TIMEOUT = 1.5
CONNECT_TIMEOUT = 3.0
RESOLVE_TIMEOUT = 1.5
# An absent Mac is looked for again after this long, not on every request:
# each look costs up to RESOLVE_TIMEOUT.
AWAY_SECONDS = 15.0
ADDRESS_SECONDS = 15.0
LINKS_SECONDS = 60.0

CABLE = "cable"
NETWORK = "network"


class SecondMacError(SidecarError):
    """A Mac could not be reached or could not run the model. Not the
    caller's mistake, so the daemon answers 502 for it and not 400."""
    http_status = 502
    # 503 when it was for want of room, which is worth asking again.
    status = 0


@dataclass(frozen=True)
class SecondMac:
    name: str
    hosts: tuple[str, ...]          # names or addresses, any of which reach it
    port: int = DEFAULT_PORT
    api_key: str | None = None
    use: str = "auto"               # auto | manual | off
    network: bool = False           # Wi-Fi or Ethernet when there is no cable
    pairs_with: str = "omlx"        # the local server it is a second copy of
    split: bool = True              # use a split model when neither has room
    local: bool = False             # part of the local inference setup: local_only may use it, over the cable


@dataclass(frozen=True)
class Place:
    """Where one request goes."""
    server: local.Server
    wire: str                       # the model's id on that server
    remote: bool = False
    link: str = ""
    why: str = ""
    split: str = ""                 # the second Mac's name, when it runs on both

    @property
    def who(self) -> str:
        """For served_by: who else had a part in the answer. "" for nobody."""
        return self.server.name if self.remote else f"this Mac + {self.split}" if self.split else ""

    @property
    def label(self) -> str:
        return "second Mac" if self.remote else "both Macs" if self.split else "this Mac"

    @property
    def route(self) -> tuple[str, str, dict]:
        return f"{self.server.url}/v1/chat/completions", self.wire, self.server.headers


@dataclass
class View:
    """What one oMLX says about itself now."""
    server: local.Server
    rows: list[dict] = field(default_factory=list)
    active: int = 0
    used: int = 0
    ceiling: int = 0                # 0: no limit reported

    def row(self, wire: str) -> dict | None:
        exact = next((r for r in self.rows if r["name"] == wire), None)
        if exact is not None:
            return exact
        # One model has two ids: "Qwen4-X" from a model folder, and
        # "mlx-community--Qwen4-X" from the Hugging Face cache. The two Macs
        # need not have downloaded it the same way.
        # Under another publisher's name it is another model.
        return next((r for r in self.rows if _tail(r["name"]) == _tail(wire)
                     and _same_org(r["name"], wire)), None)

    @property
    def busy(self) -> int:
        return max(self.active, _running(self.server.url))

    @property
    def free(self) -> int:
        """Bytes a model could have now. Idle ones make way for it."""
        if not self.ceiling:
            return 1 << 62
        return max(0, self.ceiling - (self.used if self.busy else 0))

    def has_room(self, row: dict, size: int | None = None) -> bool:
        """Whether the model can be in memory. oMLX's ceiling already
        follows its safe/balanced/aggressive setting and what other apps
        hold, so that setting decides here too. An idle model is evicted to
        make room; one that is answering is not."""
        if row.get("loaded") or not self.ceiling:
            return True
        size = size or row["size_bytes"]
        if row.get("size_estimated"):
            size = min(size, known_memory(row["name"]) or size)
        return size <= self.free

    def fits_beside(self, row: dict) -> bool:
        """Whether the model fits without anything making way for it. No if
        oMLX reports no limit: then there is no telling."""
        return bool(self.ceiling) and row["size_bytes"] <= self.ceiling - self.used


def _tail(name: str) -> str:
    return re.split(r"--|/", name)[-1].lower()


def _org(name: str) -> str:
    """Who published it, or "" where the name does not say."""
    parts = re.split(r"--|/", name)
    return parts[-2].lower() if len(parts) > 1 else ""


def _same_org(a: str, b: str) -> bool:
    return not _org(a) or not _org(b) or _org(a) == _org(b)


def here(config: Config) -> local.Server | None:
    """This Mac's oMLX: the server the second Mac stands in for."""
    mac = second(config)
    return local.server(config, mac.pairs_with if mac else "omlx")


# Bytes in memory for models whose files say something else. Qwen4 carries a
# 12 GiB lookup table that oMLX leaves on the SSD, so 33 GiB of files run in
# 22. Without this it would be judged too big for a 36 GB Mac until the first
# time it was loaded there.
_IN_MEMORY = {"qwen4-35b-a3b-oq4e-mtp": 22 * 1024 ** 3}


def known_memory(name: str) -> int:
    return _IN_MEMORY.get(_tail(name), 0)


# ── configuration ────────────────────────────────────────────────────────


def second(config: Config) -> SecondMac | None:
    """The declared second Mac, or None. A broken entry is ignored."""
    spec = config.second_mac or {}
    hosts = spec.get("hosts") or spec.get("host") or []
    hosts = [hosts] if isinstance(hosts, str) else hosts if isinstance(hosts, (list, tuple)) else []
    hosts = tuple(h.strip() for h in hosts if isinstance(h, str) and h.strip())
    if not hosts:
        return None
    name = spec.get("name") or DEFAULT_NAME
    try:
        port = int(DEFAULT_PORT if spec.get("port") is None else spec["port"])
    except (TypeError, ValueError):
        port = 0
    if not isinstance(name, str) or not local.NAME_RE.match(name) or not 0 < port < 65536:
        logger.warning("ignoring second_mac: bad name or port")
        return None
    if not all(isinstance(spec.get(k), (str, type(None))) for k in ("api_key", "pairs_with")):
        logger.warning("ignoring second_mac: api_key and pairs_with are text")
        return None
    use = spec.get("use") or "auto"
    return SecondMac(name=name, hosts=hosts, port=port, api_key=spec.get("api_key") or None,
                     use=use if use in USES else "off", network=spec.get("network") is True,
                     pairs_with=spec.get("pairs_with") or "omlx", split=spec.get("split") is not False,
                     local=spec.get("local") is True)


def parse_host(text: str) -> tuple[str, int | None]:
    """("other.local", 8000) from a name, an address, host:port or a URL."""
    text = (text or "").strip()
    try:
        parsed = urlparse(text if "://" in text else f"//{text}")
        return (parsed.hostname or "", parsed.port)
    except ValueError:
        return "", None


# ── the link ─────────────────────────────────────────────────────────────


def _run(cmd: list[str], timeout: float = 5.0) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _cable_interfaces() -> set[str]:
    """This Mac's Thunderbolt ports, any bridge made of them, and what a USB
    cable between two Macs makes.

    The last is a USB Ethernet interface that macOS does not list among its
    hardware ports; an Ethernet adapter, which leads to a network, it does."""
    if platform.system() != "Darwin":
        return set()
    listed = dict((dev, port) for port, dev in re.findall(
        r"Hardware Port: ([^\n]*)\nDevice: (\S+)", _run(["networksetup", "-listallhardwareports"])))
    ports = {dev for dev, port in listed.items() if port.startswith("Thunderbolt")}
    out = set(ports)
    for block in re.split(r"\n(?=\S)", _run(["ifconfig", "-v"])):
        name = block.split(":", 1)[0]
        if name.startswith("bridge") and set(re.findall(r"member: (\S+)", block)) & ports:
            out.add(name)
        if name not in listed and "type: USB Ethernet" in block and "status: active" in block:
            out.add(name)
    return out


_lock = threading.Lock()
_links: tuple[float, set[str]] = (0.0, set())
_addresses: dict[tuple, tuple[float, list[tuple[str, str]]]] = {}
_away: dict[tuple, float] = {}
_in_flight: dict[str, int] = {}


def forget() -> None:
    """Drop what is remembered about the link, after a settings change."""
    global _links
    with _lock:
        _links = (0.0, set())
        _addresses.clear()
        _away.clear()
    split.forget()


def link_of(address: str) -> str:
    """CABLE when packets to this address go straight to the other Mac."""
    global _links
    when, cable = _links
    if time.time() - when > LINKS_SECONDS:
        cable = _cable_interfaces()
        _links = (time.time(), cable)
    if "%" in address:
        return CABLE if address.split("%")[1] in cable else NETWORK
    m = re.search(r"interface: (\S+)", _run(["route", "-n", "get", address]))
    return CABLE if m and m.group(1) in cable else NETWORK


def _resolve(host: str) -> list[str]:
    """Addresses for a name: IPv4, then IPv6 ones good only on one link,
    which are all a USB cable has. In a thread with a limit: looking up the
    .local name of a Mac that is asleep takes the system five seconds."""
    found: dict[int, list[str]] = {socket.AF_INET: [], socket.AF_INET6: []}

    def look(family: int) -> None:
        try:
            for info in socket.getaddrinfo(host, None, family, socket.SOCK_STREAM):
                address = info[4][0]
                if family == socket.AF_INET6:
                    if not address.startswith("fe80") or not info[4][3]:
                        continue
                    address = f"{address.split('%')[0]}%{socket.if_indextoname(info[4][3])}"
                if address not in found[family]:
                    found[family].append(address)
        except OSError:
            pass

    # Together: the one the name does not have is the one that takes long.
    threads = [threading.Thread(target=look, args=(f,), daemon=True) for f in found]
    for t in threads:
        t.start()
    until = time.time() + RESOLVE_TIMEOUT
    for t in threads:
        t.join(max(0.0, until - time.time()))
    return [*found[socket.AF_INET], *found[socket.AF_INET6]]


def addresses(mac: SecondMac) -> list[tuple[str, str]]:
    """[(address, link)], cable first, whether or not the link is allowed."""
    now = time.time()
    key = (mac.hosts, mac.port)
    with _lock:
        hit = _addresses.get(key)
    if hit and now - hit[0] < ADDRESS_SECONDS:
        return hit[1]
    seen: dict[str, str] = {}
    for host in mac.hosts:
        for address in _resolve(host):
            seen.setdefault(address, link_of(address))
    out = sorted(seen.items(), key=lambda a: a[1] != CABLE)
    with _lock:
        _addresses[key] = (now, out)
    return out


def _server(mac: SecondMac, address: str) -> local.Server:
    host = f"[{address}]" if ":" in address else address
    return local.Server(name=mac.name, url=f"http://{host}:{mac.port}", api_key=mac.api_key)


def _allowed(mac: SecondMac) -> list[tuple[str, str]]:
    return [(a, link) for a, link in addresses(mac) if link == CABLE or mac.network]


# ── what each Mac is doing ───────────────────────────────────────────────


def _running(url: str) -> int:
    with _lock:
        return _in_flight.get(url, 0)


@contextmanager
def in_use(place: Place):
    """Count a request against its Mac while it runs. Two requests that
    arrive together would both be told by oMLX that nothing is running."""
    url = place.server.url
    with _lock:
        _in_flight[url] = _in_flight.get(url, 0) + 1
    try:
        yield
    finally:
        with _lock:
            _in_flight[url] -= 1


def look(srv: local.Server, timeout: float) -> View | None:
    """None when it does not answer, refuses the key, or makes no sense."""
    try:
        return _look(srv, timeout)
    except (ValueError, TypeError, AttributeError, KeyError):
        logger.warning("%s at %s answered with something other than oMLX does", srv.name, srv.url)
        logger.debug("what went wrong", exc_info=True)
        return None


def _look(srv: local.Server, timeout: float) -> View | None:
    rows = local.listing(srv, timeout)
    if rows is None:
        return None
    s = local._get(srv, "/api/status", timeout) or {}
    return View(server=srv, rows=rows,
                active=int(s.get("active_requests") or 0) + int(s.get("waiting_requests") or 0),
                used=int(s.get("model_memory_used") or 0),
                ceiling=int(s.get("model_memory_max") or 0))


def unload_idle(view: View) -> bool:
    """Drop the models this Mac holds. For one that is not busy. True when
    something was dropped."""
    dropped = False
    srv = view.server
    for row in view.rows:
        if not row["loaded"]:
            continue
        try:
            url = f"{srv.url}/v1/models/{local.quote(row['name'], safe='')}/unload"
            r = (httpx.post(url, headers=srv.headers, timeout=15.0) if srv.on_this_machine
                 else post(url, json={}, headers=srv.headers, timeout=15.0))
            dropped = r.status_code == 200 or dropped
        except httpx.HTTPError:
            logger.debug("could not unload %s", row["name"], exc_info=True)
    return dropped


def _look_there(mac: SecondMac) -> tuple[View, str] | None:
    key = (mac.hosts, mac.port, mac.api_key, mac.network)
    with _lock:
        if time.time() - _away.get(key, 0.0) < AWAY_SECONDS:
            return None
    for address, link in _allowed(mac):
        view = look(_server(mac, address), THERE_TIMEOUT)
        if view is not None:
            return view, link
    with _lock:
        _away[key] = time.time()
    return None


# ── choosing ─────────────────────────────────────────────────────────────


def _there(mac: SecondMac, wire: str, why: str, fits: int | None = None,
           busier: int | None = None, loaded: bool = False) -> Place | None:
    """The other Mac, if it is there, has the model, and is any better."""
    seen = _look_there(mac)
    if seen is None:
        return None
    view, link = seen
    row = view.row(wire)
    if row is None or row["kind"] != "chat" or row.get("split") or loaded and not row["loaded"]:
        return None
    if busier is not None and view.busy >= busier:
        return None
    if fits is not None:
        # A size measured here beats that Mac's estimate from its files.
        size = min(fits, row["size_bytes"]) if row["size_estimated"] and fits else None
        if not view.has_room(row, size):
            return None
    return Place(view.server, row["name"], remote=True, link=link, why=why)


def for_request(mac: SecondMac) -> SecondMac | None:
    """The second Mac as this request may use it. None when the request must
    stay on this machine and the second Mac is not part of the local setup.
    When it is, the cable only, split or whole: a Wi-Fi hop is not what that
    setting vouches for."""
    if not private.model_here():
        return mac
    return replace(mac, network=False) if mac.local else None


def is_local_second(model: str, config: Config) -> bool:
    """Whether `model` is on a second Mac that counts as local."""
    mac = second(config)
    return bool(mac and mac.local and local.split(model)[0] == mac.name
                and local.server(config, mac.name) is None)


def first(model: str, config: Config, need: int | None = 0) -> Place | None:
    """Where to send a request for this model. None when no second Mac is
    involved, and the caller carries on as it always did. `need` is the room
    the request takes, from split.tokens()."""
    if not local.is_server_model(model):
        return None
    mac = second(config)
    name, wire = local.split(model)
    if mac is None:
        return None
    if private.model_here():
        # local_only is a promise about this machine, and so are the names
        # `local`, `local-alt` and `local-code`, unless the user has said the
        # second Mac is part of the local setup (`mac set --local on`).
        usable = for_request(mac)
        if usable is None:
            if name == mac.name and local.server(config, name) is None:
                raise private.LocalOnlyError(
                    f"local_only: {model} (the second Mac) would leave this machine. "
                    "To count it as local: llm-sidecar mac set --local on")
            return None
        mac = usable

    if name == mac.name and local.server(config, name) is None:
        # Named outright, so `manual` allows it and there is no choosing.
        if mac.use == "off":
            raise SidecarError(f"{model}: the second Mac is turned off. "
                               "Turn it on with: llm-sidecar mac set --use auto")
        seen = _look_there(mac)
        if seen is None:
            raise SecondMacError(f"{model}: {diagnose(config)['message']}")
        view, link = seen
        row = view.row(wire)
        if row is None:
            raise SidecarError(f"{model}: {mac.name} does not have that model. "
                               "What it has: llm-sidecar mac")
        return Place(view.server, row["name"], remote=True, link=link, why="named")

    srv = local.server(config, name)
    off = SidecarError(f"{model} runs on both Macs, and the second Mac is turned off. "
                       "Turn it on with: llm-sidecar mac set --use auto")
    if name != mac.pairs_with or srv is None or not srv.on_this_machine:
        return None
    named = _tail(wire).endswith(split.SUFFIX)
    if mac.use == "off" and named:
        raise off

    here = Place(srv, wire)
    view = look(srv, HERE_TIMEOUT)
    if view is None:
        return (_there(mac, wire, "oMLX is not running on this Mac") or here) if mac.use == "auto" else None
    row = view.row(wire)
    both = split.row_for(view, wire)
    if mac.use != "auto" and (row is None or not row.get("split")):
        return None
    if row is not None and row.get("split"):
        # Named outright, or this Mac has it only in that form.
        if mac.use == "off":
            raise off
        both = row
        better = None if named or mac.use != "auto" else _there(
            mac, wire, "it can run whole there", fits=0, loaded=row["loaded"], busier=1 if row["loaded"] else None)
        if better is None and not named and not mac.split:
            raise SidecarError(f"{model} is set up in oMLX to run on both Macs, and splitting is turned off. "
                               "Turn it on with: llm-sidecar mac set --split on")
        place = better or _split(mac, view, both, need, "named" if named else "split across both")
        if place is None and not _allowed(mac):
            raise SecondMacError(f"{model} is split across both Macs. {diagnose(config)['message']}")
        trouble = split.off_the_cable(mac, view, both) if place is None else ""
        if trouble:
            raise SecondMacError(f"{model} is split across both Macs, and {trouble}")
        if place is None and need is not None and not row["loaded"] and need <= split.CONTEXTS[0]:
            raise SecondMacError(f"{model} is split across both Macs, and could not be started: "
                                 + (split.why_not_started(both) or "the other Mac is not answering"))
        if place is None:
            raise SidecarError(f"{model} is split across both Macs, and " + (
                "takes no images, `seed`, `logprobs` or `logit_bias` like that" if need is None else
                f"holds {split.holds(view, both)} tokens like that; this request needs about {need}")
                + ". Use the model without the split")
        return place
    if row is None:
        return _there(mac, wire, "this Mac does not have the model") or here
    if both is not None and mac.split and both["loaded"] and not row["loaded"]:
        # One Mac answers several times faster than a split, so the split is
        # only for when loading the whole model would push something out.
        place = None if view.fits_beside(row) else (
            _there(mac, wire, "it is in memory there, whole", fits=0, loaded=True, busier=1)
            or _split(mac, view, both, need, "already in memory, split across both"))
        if place:
            return place
    if not view.has_room(row):
        return (_there(mac, wire, "this Mac has no room for it now", fits=row["size_bytes"])
                or (_split(mac, view, both, need, "neither Mac has room for all of it") if mac.split else None)
                or here)
    if view.busy:
        # To whichever has less to do; between equals, moving gains nothing.
        return _there(mac, wire, "this Mac is busier", fits=row["size_bytes"], busier=view.busy) or here
    return here


def _split(mac: SecondMac, view: View, row: dict | None, need: int | None, why: str) -> Place | None:
    if row is None or not split.ready(mac, view, row, need):
        return None
    return Place(view.server, row["name"], split=mac.name, why=why)


def other(model: str, config: Config, tried: Place) -> Place | None:
    """The Mac not tried yet, after the first one failed, or None."""
    mac = second(config)
    mac = for_request(mac) if mac else None
    if mac is None or mac.use != "auto":
        return None
    name, wire = local.split(model)
    if name != mac.pairs_with:
        return None                 # the second Mac was named outright
    if tried.remote:
        # Look for it afresh next time: it has just stopped answering.
        with _lock:
            _addresses.clear()
        srv = local.server(config, name)
        return Place(srv, wire, why=f"{mac.name} failed") if srv else None
    return _there(mac, wire, "this Mac could not answer")


def in_shares(model: str, config: Config, error: Exception, need: int | None) -> Place | None:
    """The model cut across both Macs, after neither had the memory to run it
    whole. The sizes first() goes by are estimates; a refusal is not. None when
    there is no split set up, it may not be used, or the refusal was about
    something other than memory."""
    if not _memory(error) or need is None:
        return None
    mac = second(config)
    mac = for_request(mac) if mac else None
    if mac is None or mac.use != "auto" or not mac.split:
        return None
    name, wire = local.split(model)
    srv = local.server(config, name)
    if name != mac.pairs_with or srv is None or not srv.on_this_machine:
        return None
    view = look(srv, HERE_TIMEOUT)
    row = split.row_for(view, wire) if view else None
    if row is None:
        return None
    if not row["loaded"] and _wait_until_idle(mac):
        split.try_again(row["split"])       # it may have failed only for being busy
        view = look(srv, HERE_TIMEOUT)
        row = split.row_for(view, wire) if view else None
    return _split(mac, view, row, need, "neither Mac could hold all of it") if row else None


# How long a split is worth waiting for: its other half cannot be loaded
# beside a model the second Mac is answering with.
BUSY_WAIT_S = 120.0
BUSY_POLL_S = 1.0


def _wait_until_idle(mac: SecondMac) -> bool:
    """Wait for the second Mac to finish what it is doing. True when this had
    to wait and it did finish."""
    until = time.time() + BUSY_WAIT_S
    waited = False
    while True:
        seen = _look_there(mac)
        if seen is None or not seen[0].busy:
            return waited and seen is not None
        if time.time() >= until:
            return False
        if not waited:
            logger.info("waiting for %s to finish before splitting", mac.name)
            waited = True
        time.sleep(BUSY_POLL_S)


def stop_split(model: str, config: Config, error: Exception) -> bool:
    """Stop a split that is in memory and idle, after another model was refused
    for memory. True when one was stopped. oMLX does not do this itself: the
    split runs in processes of its own, which it counts as other apps."""
    mac = second(config)
    if mac is None or mac.use == "off" or not _memory(error):
        return False
    srv = local.server(config, mac.pairs_with)
    if srv is None or not srv.on_this_machine or _running(srv.url):
        return False
    view = look(srv, HERE_TIMEOUT)
    if view is None or view.active:
        return False
    wanted = split.row_for(view, local.split(model)[1])
    held = [r for r in view.rows if r.get("split") and r["loaded"]
            # not the one being asked for: it would only be loaded again
            and not (wanted and r["name"] == wanted["name"] and local.split(model)[0] == srv.name)]
    return bool(held) and unload_idle(replace(view, rows=held))


def drop_loaded(place: Place, error: Exception) -> bool:
    """Unload the model that was asked for, after its own Mac refused it for
    memory while holding it. True when it was unloaded. Loaded just after
    another model left, oMLX can count memory it has not given back, and then
    has no room for any prompt until the model is loaded again."""
    if place.split or not _memory(error) or _running(place.server.url):
        return False
    view = look(place.server, HERE_TIMEOUT)
    if view is None or view.active:
        return False
    row = view.row(place.wire)
    return bool(row and row["loaded"]) and unload_idle(replace(view, rows=[row]))


def models(config: Config, but_not: set[str] = frozenset()) -> list[ModelInfo]:
    """Chat models on the second Mac, as local/<its name>/<model>, without
    those whose _tail() is in `but_not`. [] when it is away, not `auto`, or
    the request may not leave this machine."""
    mac = second(config)
    mac = for_request(mac) if mac else None
    if mac is None or mac.use != "auto":
        return []
    seen = _look_there(mac)
    return [ModelInfo(id=local.model_id(mac.name, r["name"]), name=f"{r['name']} ({mac.name})",
                      context_length=r["context_length"], size_bytes=r["size_bytes"],
                      vision=r.get("vision", False))
            for r in (seen[0].rows if seen else [])
            if r["kind"] == "chat" and _tail(r["name"]) not in but_not]


def should_move(error: Exception, place: Place) -> bool:
    """Whether a failure is about the Mac rather than the request.

    A read timeout is neither: the model was working on it, and starting a
    five-minute answer again on the other Mac doubles the wait."""
    if isinstance(error, (httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout)):
        return False
    if isinstance(error, httpx.TransportError):
        return True
    if place.remote and (isinstance(error, ValueError) or getattr(error, "status", None) is not None):
        # An answer that is no answer: not JSON, no choices, or an error
        # inside a 200 (client.UpstreamError). This Mac may well do better.
        return True
    if _memory(error):
        return True         # also inside a 200, from this Mac
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        return (status >= 500 or status in (404, 409, 429) or _no_room(error)
                or (place.remote and status in (401, 403)))
    return False


def _no_room(error: Exception | None) -> bool:
    """The Mac is full. oMLX says so with a 507, or, for a prompt that would
    not fit beside the model, with a 400 whose body explains."""
    if _memory(error):
        return True
    return isinstance(error, httpx.HTTPStatusError) and error.response.status_code in (429, 503, 507)


def _memory(error: Exception | None) -> bool:
    """The refusal is about memory: the model or the prompt does not fit,
    which waiting does not cure, as against a queue that is full. It can also
    come inside a 200, once the server has begun reading the prompt."""
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
    elif getattr(error, "status", None) is not None:
        status = error.status
    else:
        return False
    said = _said(error).lower()
    return status == 507 or any(s in said for s in _MEMORY_WORDS)


_MEMORY_WORDS = ("memory guard", "does not fit", "memory limit exceeded")
# Said while it was reading the prompt: the model itself did fit.
_PROMPT_WORDS = ("prefill", "rejected this prompt")
TOO_LONG = ("The model fits, but this prompt did not fit beside it. Start a new conversation or send "
            "less text, close apps to free memory, or use a smaller model.")


def ran_out(error: Exception, model: str, place: Place) -> SecondMacError:
    """Out of memory with part of the reply already sent."""
    out = SecondMacError(f"{model} ran out of memory on {place.server.name if place.remote else place.label} before the reply finished. "
                         f"{_said(error)}")
    out.status = 507
    return out


def _advice(*errors: Exception | None) -> str:
    said = [_said(e).lower() for e in errors if _memory(e)]
    return f" {TOO_LONG}" if any(w in s for s in said for w in _PROMPT_WORDS) else ""


def _said(error: Exception) -> str:
    """The server's own words where it gave some."""
    if isinstance(error, httpx.HTTPStatusError):
        try:
            body = error.response.json()
            err = body.get("error")
            text = body.get("detail") or (err.get("message") if isinstance(err, dict) else err)
        except (ValueError, AttributeError, httpx.HTTPError):
            text = None
        return f"HTTP {error.response.status_code}" + (f": {shorten(str(text), 500)}" if text else "")
    if isinstance(error, httpx.ConnectError):
        return "oMLX is not answering"
    return str(error) or type(error).__name__


def explain(error: Exception, model: str, config: Config, tried: Place,
            then: Exception | None = None) -> SecondMacError:
    """One error that says what happened on each Mac."""
    mac = second(config)
    name = mac.name if mac else DEFAULT_NAME
    if then is not None:
        here, there = (_said(then), _said(error)) if tried.remote else (_said(error), _said(then))
    elif tried.remote:
        out = SecondMacError(f"{model} on {name}: {_said(error)}{_advice(error)}")
        out.status = 507 if _memory(error) else 503 if _no_room(error) else 0
        return out
    else:
        here = _said(error)
        there = diagnose(config, quick=True, model=model)["message"]
    out = SecondMacError(f"{model} could not run on either Mac. This Mac: {here}. {name}: {there}"
                         f"{_advice(error, then)}")
    out.status = (507 if _memory(error) or _memory(then) else
                  503 if _no_room(error) or _no_room(then) else 0)
    return out


def no_think_fields(model: str, config: Config, place: Place | None = None) -> dict:
    """As local.no_think_fields, for a model named on the second Mac: the
    runtime is the same, so the setting is that of the server it pairs with."""
    mac = second(config)
    name, wire = local.split(model)
    if mac and name == mac.name and local.server(config, name) is None:
        model = local.model_id(mac.pairs_with, wire)
        if local.server(config, mac.pairs_with) is None:
            return dict(local.NO_THINK)
    fields = local.no_think_fields(model, config)
    if (place and place.split) or wire.endswith(split.SUFFIX):
        # oMLX puts "none" in the model's own words for a model it runs
        # whole, and not for one it splits: Qwen4 then refuses the request.
        fields.pop("reasoning_effort", None)
    return fields


# ── talking to it ────────────────────────────────────────────────────────


def _socket_options() -> list[tuple[int, int, int]]:
    """Keepalive that notices within about 20 s that the other end is gone.

    A pulled cable sends nothing: without this, a request waiting for its
    answer waits out the whole request timeout, five minutes."""
    out = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    # Python on macOS does not name TCP_KEEPALIVE (idle seconds) everywhere.
    idle = getattr(socket, "TCP_KEEPIDLE", None) or getattr(socket, "TCP_KEEPALIVE", None) \
        or (0x10 if platform.system() == "Darwin" else None)
    for opt, value in ((idle, 10), (getattr(socket, "TCP_KEEPINTVL", None), 3),
                       (getattr(socket, "TCP_KEEPCNT", None), 3)):
        if opt is not None:
            out.append((socket.IPPROTO_TCP, opt, value))
    return out


def _client_args(timeout: float) -> dict:
    # trust_env off: a proxy meant for the internet has no route to a cable,
    # and must not be handed the prompt.
    return {"timeout": httpx.Timeout(timeout, connect=CONNECT_TIMEOUT), "trust_env": False}


def post(url: str, json: dict, headers: dict, timeout: float) -> httpx.Response:
    with httpx.Client(transport=httpx.HTTPTransport(socket_options=_socket_options()),
                      **_client_args(timeout)) as c:
        return c.post(url, json=json, headers=headers)


def async_client(timeout: float) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.AsyncHTTPTransport(socket_options=_socket_options()),
        **_client_args(timeout))


# ── saying what is wrong ─────────────────────────────────────────────────


def _mac_on_cable() -> str | None:
    """The kind of Mac plugged into a Thunderbolt port ("MacBook Pro"), or
    None. A dock or a display is not one."""
    if platform.system() != "Darwin":
        return None
    try:
        buses = json.loads(_run(["system_profiler", "SPThunderboltDataType", "-json"], 10.0)
                           or "{}").get("SPThunderboltDataType") or []
    except ValueError:
        return None
    for bus in buses:
        for item in bus.get("_items") or []:
            name = item.get("device_name_key") or item.get("_name") or ""
            if re.match(r"(MacBook|Mac |iMac)", name):
                return name
    return None


def _knock(srv: local.Server) -> str:
    """ok | key | loading | refused | blocked | silent | other"""
    try:
        r = httpx.get(f"{srv.url}/v1/models", headers=srv.headers, timeout=THERE_TIMEOUT,
                      trust_env=False)
    except httpx.ConnectError as e:
        # macOS answers "no route to host" for an app the user has not
        # allowed on the local network.
        return "blocked" if "no route" in str(e).lower() else "refused"
    except httpx.HTTPError:
        return "silent"
    if r.status_code in (401, 403):
        return "key"
    if r.status_code == 503:
        return "loading"
    return "ok" if r.status_code == 200 else "other"


def diagnose(config: Config, quick: bool = False, model: str | None = None) -> dict:
    """{"state", "message", "link", "address"}: whether the second Mac can be
    used now and, when not, the one thing to fix.

    `quick` skips asking macOS what is on the cable, which takes a second."""
    mac = second(config)
    if mac is None:
        return {"state": "none", "message": "No second Mac is set up."}
    out = {"state": "away", "link": "", "address": ""}
    if mac.use == "off":
        return {**out, "state": "off", "message": f"{mac.name} is turned off in settings."}
    found = addresses(mac)
    cable = None if quick else _mac_on_cable()
    names = " or ".join(mac.hosts)
    if not found:
        if cable:
            return {**out, "message":
                    f"A {cable} is connected by Thunderbolt, but {names} cannot be found. Check that "
                    "it is awake and that this is its name (System Settings, General, Sharing, "
                    "Local hostname)."}
        return {**out, "message": f"{names} cannot be found on the cable or the network. "
                                  "Check that it is awake and connected."}
    allowed = _allowed(mac)
    if not allowed:
        extra = (f" A {cable} is plugged in by Thunderbolt, but traffic is not using the cable: "
                 "check Thunderbolt Bridge in System Settings, Network, on both Macs." if cable else "")
        return {**out, "state": "not_on_cable", "link": found[0][1], "address": found[0][0], "message":
                f"{mac.name} is on the network but not on the cable, and only the cable is "
                f"allowed.{extra} To allow Wi-Fi: llm-sidecar mac set --wifi on"}
    said = {}
    for address, link in allowed:
        said[(address, link)] = result = _knock(_server(mac, address))
        if result == "ok":
            break
    # The most telling answer: a wrong key says more than a second address
    # that timed out.
    order = ("ok", "key", "loading", "other", "blocked", "refused", "silent")
    (address, link), result = min(said.items(), key=lambda kv: order.index(kv[1]))
    out.update(link=link, address=address)
    by = "the cable" if link == CABLE else "the network"
    if result != "ok":
        serve = "omlx serve --host :: --api-key <key>"
        return {**out, "state": result, "message": {
            "key": f"{mac.name} refused the API key. Give the one its oMLX uses: "
                   "llm-sidecar mac set --api-key <key>",
            "loading": f"{mac.name}: oMLX is still starting.",
            "other": f"{mac.name} answers on port {mac.port}, but not like oMLX.",
            "blocked": f"{mac.name} cannot be reached at {address}. If it is awake, allow this app "
                       "in System Settings, Privacy & Security, Local Network.",
            "refused": f"{mac.name} is connected by {by}, but oMLX is not answering on port "
                       f"{mac.port}. Start it there so other machines can reach it: {serve}",
            "silent": f"{mac.name} was found at {address}, but does not answer. It may be asleep, or "
                      f"its firewall may be blocking port {mac.port}.",
        }[result]}
    view = look(_server(mac, address), THERE_TIMEOUT)
    if view is None:
        return {**out, "message": f"{mac.name} stopped answering."}
    if model is not None:
        wire = local.split(model)[1]
        row = view.row(wire)
        if row is None:
            return {**out, "state": "no_model", "message":
                    f"it does not have {wire}. Download it on that Mac to use it there."}
        if not view.has_room(row):
            return {**out, "state": "full", "message": "it has no room for the model now."}
    return {**out, "state": "ready", "message": f"{mac.name} is ready, over {by}."}


def brief(config: Config) -> dict | None:
    """One line's worth, for `status`, which the dashboard polls."""
    mac = second(config)
    if mac is None:
        return None
    d = diagnose(config, quick=True)
    return {"name": mac.name, "use": mac.use, "state": d["state"], "message": d["message"]}


def status(config: Config) -> dict | None:
    """The second Mac for `llm-sidecar mac` and status, or None."""
    mac = second(config)
    if mac is None:
        return None
    d = diagnose(config)
    out = {"name": mac.name, "hosts": list(mac.hosts), "port": mac.port, "use": mac.use,
           "wifi": mac.network, "local": mac.local, "pairs_with": mac.pairs_with, **d,
           "models": [], "shared": [], "split": [], "busy": 0}
    if d["state"] != "ready":
        return out
    view = look(_server(mac, d["address"]), THERE_TIMEOUT)
    if view is None:
        return out
    srv = local.server(config, mac.pairs_with)
    here = (local.listing(srv) if srv else None) or []
    tails = {_tail(r["name"]) for r in here if r["kind"] == "chat"}
    out["split"] = [r["name"] for r in here if r.get("split")]
    chat = [r for r in view.rows if r["kind"] == "chat"]
    out.update(busy=view.busy,
               models=[{"name": r["name"], "loaded": bool(r["loaded"]), "size_bytes": r["size_bytes"]}
                       for r in chat],
               shared=[r["name"] for r in chat if _tail(r["name"]) in tails])
    return out


def find(port: int = DEFAULT_PORT) -> list[dict]:
    """Macs on the other end of a cable that run oMLX.

    Reads /health, which oMLX answers without a key, and sends nothing."""
    out = []
    for iface in sorted(_cable_interfaces()):
        has = _run(["ifconfig", iface])
        if "inet6 fe80" in has and "inet " not in has:
            mine = set(re.findall(r"inet6 (fe80\S+)", has))
            for address in sorted(set(re.findall(
                    r"from (fe80\S+?),", _run(["ping6", "-c", "2", "-I", iface, f"ff02::1%{iface}"], 4.0))) - mine):
                out.append(_found(address, port))
            continue
        if "inet " not in has:
            continue
        # Everything on the link answers this, which fills the ARP table.
        _run(["ping", "-c", "2", "-t", "2", "-I", iface, "224.0.0.1"], 4.0)
        for address in re.findall(r"\((\d+\.\d+\.\d+\.\d+)\) at [0-9a-f]+:",
                                  _run(["arp", "-an", "-i", iface])):
            if address.startswith("224.") or address.endswith(".255"):
                continue
            out.append(_found(address, port))
    return out


def _found(address: str, port: int) -> dict:
    host = f"[{address}]" if ":" in address else address
    try:
        r = httpx.get(f"http://{host}:{port}/health", timeout=THERE_TIMEOUT, trust_env=False)
        runs = "engine_pool" in r.json()
    except (httpx.HTTPError, ValueError, TypeError):
        runs = False
    try:
        name = socket.gethostbyaddr(address)[0]
    except OSError:
        name = ""
    return {"address": address, "name": name.split("%")[0], "omlx": runs}
