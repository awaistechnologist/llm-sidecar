"""One model split across both Macs by oMLX, for when neither has room for it.

macs.py picks a Mac to run a model whole, which is faster. This is what it
turns to when there is no such Mac: each holds some of the layers, so each
needs only part of the memory.

In oMLX a split is set up per model folder, and replaces running that folder
whole. So `llm-sidecar mac split` makes a second folder of links to the same
files, named <model>-split, and sets up the split on that. Both then exist as
models of this Mac's oMLX, take no extra disk, and either can be used.

Where the model is cut is decided again when it has to be: if the last cut
gives a Mac more than it has free now, oMLX is asked for another.
"""

from __future__ import annotations

import json
import logging
import os
import re
import socket
import subprocess
import threading
import time
from pathlib import Path

import httpx

from . import config as config_mod
from . import local, macs, setup
from .config import Config

logger = logging.getLogger("llm_sidecar.split")

GIB = 1024 ** 3
SUFFIX = "-split"
# Kept free on each Mac beside its layers: context, and the rank's own process.
RESERVE = 2 * GIB
START_TIMEOUT = 600.0
# After oMLX could not start or cut the split, it is not asked again on every
# request: each try takes seconds.
CONTEXTS = (262144, 131072, 65536, 32768, 16384, 8192)
RETRY_SECONDS = 60.0

ROOM_UNKNOWN = 1 << 62

_lock = threading.Lock()
_failed: dict[str, float] = {}
_reason: dict[str, str] = {}


def contexts(longest: int | None, need: int) -> list[int]:
    """What to ask room for, longest first."""
    return [c for c in CONTEXTS if c >= need and (c <= (longest or CONTEXTS[0]) or c == CONTEXTS[-1])]


def try_again(name: str) -> None:
    """Forget that this split could not be started a moment ago."""
    _failed.pop(name, None)


def forget() -> None:
    _failed.clear()
    _reason.clear()


def why_not_started(row: dict) -> str:
    return _reason.get(row["split"], "")


def call(srv: local.Server, method: str, path: str, body: dict | None = None,
         timeout: float = 5.0) -> tuple[int, dict]:
    """oMLX's admin API: (status, answer). Status 0 when it did not answer."""
    try:
        r = httpx.request(method, f"{srv.url}/admin/api{path}", json=body, headers=srv.headers,
                          timeout=timeout, trust_env=False)
        data = r.json()
        return r.status_code, data if isinstance(data, dict) else {}
    except ValueError:
        return r.status_code, {}
    except httpx.HTTPError as e:
        return 0, {"detail": str(e) or type(e).__name__}


def why(answer: dict) -> str:
    return re.sub(r"\s+", " ", str(answer.get("detail") or "no reason given"))[:300]


def row_for(view: macs.View, wire: str) -> dict | None:
    """The row that runs this model split, or None when none is set up."""
    tail = macs._tail(wire)
    return next((r for r in view.rows if r.get("split")
                 and macs._tail(r["name"]).removesuffix(SUFFIX) == tail.removesuffix(SUFFIX)
                 and macs._same_org(r["name"], wire)), None)


def leaves_this_mac(srv: local.Server, wire: str) -> bool | None:
    """Whether running this model here would send the prompt to another Mac.
    None when oMLX should know and did not answer: that is not a no."""
    if wire.lower().endswith(SUFFIX):
        return True
    for timeout in (3.0, 15.0):         # it can be slow while it loads a model
        try:
            r = httpx.get(f"{srv.url}/v1/models/status", headers=srv.headers, timeout=timeout,
                          **({"trust_env": False} if srv.on_this_machine else {}))
            if r.status_code in (404, 405, 501):
                # Not oMLX, so it has no splits. Unless it says it is.
                known = local._get(srv, "/v1/models", timeout)
                return False if known is not None and not any(
                    m.get("owned_by") == "omlx" for m in known.get("data") or []) else None
            if r.status_code == 200:
                rows = [m for m in r.json()["models"] if m.get("id") == wire]
                return any(m.get("distributed") for m in rows) if rows else None
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return None


def _deployment(srv: local.Server, row: dict) -> dict | None:
    """How it is set up, with what makes no sense left out. None when oMLX
    does not say."""
    _, data = call(srv, "GET", "/cluster/deployments")
    given = data.get("deployments")
    d = next((d for d in (given if isinstance(given, list) else [])
              if isinstance(d, dict) and d.get("deployment_id") == row["split"]), None)
    if d is None:
        return None

    def dicts(value) -> list[dict]:
        return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []
    tokens = d.get("target_context_tokens")
    return {**d, "assignments": [a for a in dicts(d.get("assignments")) if "rank" in a and "node_id" in a],
            "hosts": [{**h, "ips": [i for i in h.get("ips") or [] if isinstance(i, str)]}
                      for h in dicts(d.get("hosts")) if isinstance(h.get("ips") or [], list)],
            "target_context_tokens": tokens if isinstance(tokens, int) and not isinstance(tokens, bool) else 0}


UNSAID = "oMLX did not say how it is set up"


def _far(hosts: list[dict]) -> list[dict]:
    return [h for h in hosts if h.get("ssh") not in ("127.0.0.1", "localhost")]


def _answers(address: str, port: int) -> bool:
    """Whether a Mac is at the address the split was given. When the cable is
    out or its address changed, oMLX takes the request and it hangs."""
    try:
        socket.create_connection((address, port), timeout=1.0).close()
        return True
    except ConnectionRefusedError:
        return True             # something is there to refuse
    except OSError:
        return False


def off_the_cable(mac: macs.SecondMac, view: macs.View, row: dict) -> str:
    """Why the halves could not talk now the way they should, or ""."""
    d = _deployment(view.server, row)
    if d is None:
        return UNSAID
    hosts = d["hosts"]
    given = [h["ips"][0] for h in _far(hosts) if h.get("ips")]
    if not mac.network and not _by_cable(hosts):
        return (f"the way to {given[0] if given else mac.name} is not the cable. Either a cable address changed "
                "(System Settings, Network), or it was set up over Wi-Fi: then run llm-sidecar mac split again")
    lost = next((a for a in given if not _answers(a, mac.port)), "")
    return (f"nothing answers at {lost}, the address it was given for {mac.name}. Check the cable, and that "
            "address in System Settings, Network") if lost else ""


def _by_cable(hosts: list[dict]) -> bool:
    """Whether the halves talk over the cable. oMLX picks the addresses, and
    takes Wi-Fi when the cable has only a self-assigned one (169.254…)."""
    far = _far(hosts)
    return bool(far) and all(h.get("ips") and macs.link_of(h["ips"][0]) == macs.CABLE for h in far)


# Tried on oMLX 0.8.8: a split answers these with an error.
NOT_SPLIT = ("seed", "logprobs", "top_logprobs", "logit_bias")


def tokens(messages: list[dict], max_tokens: int = 0, extra: dict | None = None) -> int | None:
    """Room this request needs, on the high side, or None when it holds
    something a split does not take."""
    extra = extra or {}
    if any(extra.get(k) is not None and extra[k] is not False and extra[k] != {} for k in NOT_SPLIT) \
            or extra.get("reasoning_effort") not in (None, "none", "low", "high", "xhigh"):
        return None
    if any(isinstance(m.get("content"), list) and any(
            not isinstance(p, str) and p.get("type") != "text" for p in m["content"]) for m in messages):
        return None
    said = json.dumps([messages, extra.get("tools")], ensure_ascii=False)
    return len(said.encode("utf-8", "replace")) // 3 + (max_tokens or 0)


def in_its_words(extra: dict | None) -> dict | None:
    """The caller's "none" for thinking, as a split takes it: there oMLX does
    not put it in the model's own words."""
    if not extra or extra.get("reasoning_effort") != "none":
        return extra
    out = {k: v for k, v in extra.items() if k != "reasoning_effort"}
    kwargs = out.get("chat_template_kwargs")
    return {**out, "enable_thinking": False,
            "chat_template_kwargs": {**(kwargs if isinstance(kwargs, dict) else {}), "enable_thinking": False}}


def holds(view: macs.View, row: dict) -> int:
    """The longest conversation the split has room for, in tokens, or 0 when
    oMLX does not say. Past it the split forgets the beginning, silently."""
    return (_deployment(view.server, row) or {}).get("target_context_tokens") or 0


def ready(mac: macs.SecondMac, view: macs.View, row: dict, need: int | None = 0) -> bool:
    """Whether the split can answer a request that needs room for `need`
    tokens. One that is not in memory is started first, cut to fit what each
    Mac has free."""
    if need is None:
        return False
    if not macs._allowed(mac):
        return False            # reachable only by a way that is turned off
    trouble = off_the_cable(mac, view, row)
    if trouble:
        logger.warning("%s is not used: %s", row["name"], trouble)
        return False
    if row["loaded"]:
        return need <= holds(view, row)
    with _lock:
        if time.time() - _failed.get(row["split"], 0.0) < RETRY_SECONDS:
            return False
        ok = _ready(mac, view, row, need)
        # A prompt too long for it says nothing about the next one.
        if not ok and need <= CONTEXTS[-1]:
            _failed[row["split"]] = time.time()
        return ok


def _ready(mac: macs.SecondMac, view: macs.View, row: dict, need: int) -> bool:
    seen = macs._look_there(mac)
    if seen is None:
        return False
    there = seen[0]
    # Its share is loaded beside that Mac's oMLX, which does not know to make
    # room for it. This Mac's oMLX does, for its own share.
    if not there.busy and macs.unload_idle(there):
        there = macs.look(there.server, macs.THERE_TIMEOUT) or there
    d = _deployment(view.server, row)
    ranks = sorted((d or {}).get("assignments") or [], key=lambda a: a["rank"])
    if len(ranks) != 2:
        # Set up some other way, across machines this knows nothing about.
        return d is not None and need <= d["target_context_tokens"]
    free = [view.free, there.free]
    nodes = [{"node_id": a["node_id"], "capacity_bytes": max(1, min(f, ROOM_UNKNOWN)),
              "reserve_bytes": RESERVE, "manual_memory_limit": True} for a, f in zip(ranks, free)]
    status, plan = 0, {"detail": f"no split holds {need} tokens"}
    for context in contexts(row["context_length"], need):
        ask = {"deployment_id": row["split"], "nodes": nodes, "target_context_tokens": context}
        status, plan = call(view.server, "POST", "/cluster/replan", ask, 60.0)
        if status != 400:
            break
    signature = (plan.get("plan") or {}).get("placement_signature")
    if status != 200 or not signature:
        logger.info("%s cannot be split now: %s", row["name"], why(plan))
        _reason[row["split"]] = why(plan)
        return False
    # Approving it also loads it, and clears a start that failed before: until
    # then oMLX refuses every request for the model.
    status, done = call(view.server, "POST", "/cluster/replan",
                        {**ask, "approved_placement": signature}, START_TIMEOUT)
    if status != 200:
        logger.warning("oMLX could not start %s: %s", row["name"], why(done))
        _reason[row["split"]] = why(done)
        return False
    logger.info("%s is in memory, cut to fit what each Mac has free", row["name"])
    return True


# ── setting it up ────────────────────────────────────────────────────────


def _raw(srv: local.Server, wire: str) -> dict | None:
    rows = (local._get(srv, "/v1/models/status", 5.0) or {}).get("models") or []
    same = [r for r in rows if macs._tail(r.get("id") or "") == macs._tail(wire)]
    return next((r for r in same if not r.get("distributed")), None)


def link_folder(source: Path, folder: Path) -> bool:
    """`folder` with a link to each file in `source`. False, and nothing is
    changed, when there is something there that this did not make."""
    if folder.is_symlink() or folder.exists() and not (folder.is_dir() and (_ours(folder) or not any(folder.iterdir()))):
        return False
    folder.mkdir(parents=True, exist_ok=True)
    Path(config_mod.CONFIG_DIR).mkdir(parents=True, exist_ok=True)
    for old in folder.iterdir():
        old.unlink()
    made = {}
    for f in sorted(source.iterdir()):
        (folder / f.name).symlink_to(f.resolve())
        made[f.name] = os.readlink(folder / f.name)
    (Path(config_mod.CONFIG_DIR) / "splits.json").write_text(json.dumps({**_made(), str(folder): made}), encoding="utf-8")
    return True


def _ours(folder: Path) -> bool:
    """Whether all that is in it are links link_folder made, as it made them."""
    made = _made().get(str(folder))
    return isinstance(made, dict) and all(
        f.is_symlink() and made.get(f.name) == os.readlink(f) for f in folder.iterdir())


def _made() -> dict[str, dict[str, str]]:
    """The folders link_folder made, with each link in them and where to."""
    try:
        data = json.loads((Path(config_mod.CONFIG_DIR) / "splits.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def remove_folder(folder: Path) -> bool:
    """Delete a folder made by link_folder. Left alone if there is anything
    in it that link_folder did not put there."""
    if not folder.is_dir() or not _ours(folder):
        return False
    for f in folder.iterdir():
        f.unlink()
    folder.rmdir()
    (Path(config_mod.CONFIG_DIR) / "splits.json").write_text(
        json.dumps({k: v for k, v in _made().items() if k != str(folder)}), encoding="utf-8")
    return True


def _service(address: str) -> str:
    """What System Settings calls the port that leads there."""
    port = re.search(r"interface: (\S+)", macs._run(["route", "-n", "get", address]))
    name = re.search(r"\(\d+\) ([^\n]+)\n\([^\n]*Device: " + re.escape(port.group(1)) + r"\)",
                     macs._run(["networksetup", "-listnetworkserviceorder"])) if port else None
    return name.group(1) if name else "Thunderbolt Bridge"


def _source_address(address: str) -> str:
    """This Mac's address on the way to that one."""
    out = macs._run(["route", "-n", "get", address])
    iface = re.search(r"interface: (\S+)", out)
    return macs._run(["ipconfig", "getifaddr", iface.group(1)]).strip() if iface else ""


def _can_ssh(target: str) -> bool:
    """Whether oMLX could log in, so with the options it uses. Naming its own
    key is one: ssh then no longer tries yours, unless ssh-agent holds it."""
    options = ["BatchMode=yes", "PasswordAuthentication=no", "ConnectTimeout=5", "AddressFamily=inet",
               "StrictHostKeyChecking=accept-new", "IdentityFile=~/.ssh/omlx_cluster"]
    try:
        return subprocess.run(["ssh", *(p for o in options for p in ("-o", o)), target, "true"],
                              capture_output=True, timeout=15).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _blocker(plan: dict) -> str:
    """Why oMLX would not start what it planned."""
    staging = plan.get("staging") or {}
    short = [n for n in staging.get("nodes") or [] if n.get("missing_files")]
    if plan.get("fabric_blocker"):
        said = plan["fabric_blocker"]
    elif plan.get("preflight_issues"):
        said = plan.get("preflight")
    elif short:
        said = " and ".join(f"{n['node_id']} is missing {n['missing_files']} of its {n['required_files']} files"
                            for n in short) + ". Finish the download there"
    else:
        said = staging.get("error") or plan.get("preflight")
    return str(said or "it did not say why")[:300]


def set_up(config: Config, wire: str, ui, ssh: str | None = None) -> int:
    """`llm-sidecar mac split MODEL`."""
    mac = macs.second(config)
    srv = local.server(config, mac.pairs_with) if mac else None
    if mac is None or srv is None or not srv.on_this_machine:
        ui.say(setup.BAD, "set up oMLX on both Macs first: llm-sidecar mac")
        return 1
    d = macs.diagnose(config)
    if d["state"] != "ready":
        ui.say(setup.BAD, d["message"])
        return 1
    there = macs._server(mac, d["address"])
    wire = wire.split("/")[-1]
    status, _ = call(srv, "GET", "/cluster/deployments")
    if status != 200:
        ui.say(setup.BAD, {
            0: "oMLX is not running on this Mac.",
            401: "oMLX refused the API key; splitting needs its main key.",
            403: "oMLX refused the API key; splitting needs its main key.",
        }.get(status, "splitting is turned off in oMLX. On both Macs: Settings, Advanced, "
                      "Distributed Inference, then restart oMLX"))
        return 1
    here_row, there_row = _raw(srv, wire), _raw(there, wire)
    for row, name in ((here_row, "this Mac"), (there_row, mac.name)):
        if row is None:
            ui.say(setup.BAD, f"{name} does not have {wire}. Download it there first: "
                              f"llm-sidecar mac choose {wire}")
            return 1
    if not mac.network and d["address"].startswith("169.254."):
        ui.say(setup.BAD, "oMLX does not use a cable that has only a self-assigned address "
                          f"({d['address']}); it would split over Wi-Fi. Give the cable an address on both Macs:")
        port, first = _service(d["address"]), ""
        if port.startswith("EXO "):
            # EXO's helper sets its own entries back to automatic every half hour.
            ui.out("      EXO resets its own entry for the port, so this adds one beside it.")
            port, first = "Mac cable", f"networksetup -createnetworkservice \"Mac cable\" \"{port[4:]}\" && "
        for name, end in (("this Mac:", 1), (f"{mac.name}:", 2)):
            ui.out(f"      on {name:<12} {first}networksetup -setmanual \"{port}\" 10.87.43.{end} 255.255.255.0")
        ui.out("      The name of the port can differ on the other Mac: networksetup -listnetworkserviceorder")
        return 1
    if ":" in d["address"]:
        ui.say(setup.BAD, "oMLX splits over IPv4, and this cable has only IPv6 addresses. Give each "
                          "Mac a manual IPv4 address on the cable in System Settings, Network")
        return 1
    target = ssh or mac.hosts[0]
    if not _can_ssh(target):
        ui.say(setup.BAD, f"oMLX starts its half over SSH, and {target} did not accept its login. Pair the "
                          "two Macs in oMLX's Cluster tab. If you can log in there yourself, this also works: "
                          "ssh-add, then --ssh user@host")
        return 1

    _, settings = call(srv, "GET", "/global-settings")
    dirs = (settings.get("model") or {}).get("model_dirs") or []
    if not dirs:
        ui.say(setup.BAD, "oMLX did not say where it keeps its models")
        return 1
    folder = Path(dirs[0]) / f"{re.split(r'--', here_row['id'])[-1]}{SUFFIX}"
    if not link_folder(Path(here_row["model_path"]), folder):
        ui.say(setup.BAD, f"{folder} exists and llm-sidecar did not make what is in it. Move it away first")
        return 1
    call(srv, "POST", "/reload", timeout=60.0)
    if str(here_row.get("config_model_type") or "").startswith("qwen4"):
        # A 12 GB table that need not be in memory; without this it is counted.
        call(srv, "PUT", f"/models/{folder.name}/settings", {"qwen4_ple_ssd_offload": True}, 15.0)

    view, far = macs.look(srv, 5.0), macs.look(there, 5.0)
    if view is None or far is None:
        ui.say(setup.BAD, "a Mac stopped answering; run this again")
        return 1
    nodes = [("this-mac", view.ceiling), (mac.name, far.ceiling)]
    ui.say(setup.INFO, "asking oMLX where to cut it")
    ask = {
        "model_path": str(folder), "strategy": "pipeline",
        "path_map": {mac.name: there_row["model_path"]},
        "nodes": [{"node_id": n, "capacity_bytes": c or 16 * GIB, "reserve_bytes": RESERVE,
                   "manual_memory_limit": True} for n, c in nodes],
        "hosts": [{"node_id": "this-mac", "ssh": "127.0.0.1",
                   "ips": [_source_address(d["address"]) or "127.0.0.1"]},
                  {"node_id": mac.name, "ssh": target, "ips": [d["address"]]}],
    }
    for context in contexts(here_row.get("max_context_window"), 0):
        status, plan = call(srv, "POST", "/cluster/autoconfigure",
                            {**ask, "target_context_tokens": context}, 180.0)
        if status != 400 or "fit" not in why(plan):
            break
    if status != 200 or not plan.get("ready_to_activate"):
        said = why(plan) if status != 200 else _blocker(plan)
        ui.say(setup.BAD, f"oMLX cannot split {wire}: {said}")
        for issue in plan.get("preflight_issues") or []:
            if issue.get("command"):
                ui.out(f"      {issue['command']}")
        remove_folder(folder)
        call(srv, "POST", "/reload", timeout=60.0)
        return 1
    if not mac.network and not _by_cable(plan["activation"].get("hosts") or []):
        ui.say(setup.BAD, "oMLX would not use the cable: " + (" ".join(plan.get("warnings") or [])
                          or "it chose another network") + " To split over Wi-Fi anyway: llm-sidecar mac set --wifi on")
        remove_folder(folder)
        call(srv, "POST", "/reload", timeout=60.0)
        return 1
    for said in plan.get("warnings") or []:
        ui.say(setup.WARN, str(said))
    for a in (plan.get("plan") or {}).get("assignments") or []:
        ui.out(f"      {a['node_id']:<10} {a['end_layer'] - a['start_layer']} layers, "
               f"{a['planned_weight_bytes'] / GIB:.1f} GiB")
    if not ui.confirm("Start it, to check that it works?", True, f"llm-sidecar mac split {wire} --yes"):
        remove_folder(folder)
        call(srv, "POST", "/reload", timeout=60.0)
        return 1
    if not far.busy:
        macs.unload_idle(far)
    status, done = call(srv, "POST", "/cluster/deployments", plan["activation"], START_TIMEOUT)
    if status != 200:
        ui.say(setup.BAD, f"oMLX could not start it: {why(done)}")
        remove_folder(folder)
        call(srv, "POST", "/reload", timeout=60.0)
        return 1
    forget()
    ui.say(setup.OK, f"{wire} can be split. Requests use that when neither Mac has room for all of it; "
                     f"to choose it yourself: --model {local.model_id(srv, folder.name)}")
    return 0


def take_down(config: Config, wire: str, ui) -> int:
    """`llm-sidecar mac split MODEL --off`."""
    mac = macs.second(config)
    srv = local.server(config, mac.pairs_with) if mac else None
    view = macs.look(srv, 5.0) if srv else None
    row = row_for(view, wire) if view else None
    if row is None and view:
        # After a half crashed oMLX can list it as an ordinary model.
        _, data = call(srv, "GET", "/cluster/deployments")
        tail = macs._tail(wire).removesuffix(SUFFIX) + SUFFIX
        row = next(({"split": d["deployment_id"], "name": os.path.basename(d["model"])}
                    for d in data.get("deployments") or []
                    if isinstance(d, dict) and macs._tail(str(d.get("model"))) == tail), None)
    if row is None:
        ui.say(setup.BAD, f"{wire} is not set up to be split" if view else "oMLX is not running on this Mac")
        return 1
    path = next((m.get("model_path") for m in (local._get(srv, "/v1/models/status", 5.0) or {}).get("models")
                 or [] if m.get("id") == row["name"]), None)
    status, said = call(srv, "DELETE", f"/cluster/deployments/{row['split']}", timeout=60.0)
    if status != 200:
        ui.say(setup.BAD, f"oMLX did not remove it: {why(said)}")
        return 1
    if path and os.path.basename(path).endswith(SUFFIX):
        if not remove_folder(Path(path)) and Path(path).exists():
            ui.say(setup.INFO, f"{path} was left: not everything in it was put there by llm-sidecar")
        call(srv, "POST", "/reload", timeout=60.0)
    forget()
    ui.say(setup.OK, f"{wire} is no longer split. The model itself is still on both Macs")
    return 0
