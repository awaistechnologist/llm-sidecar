"""EXO, for the models neither Mac can hold alone.

local.py knows how to talk to EXO. This is about sharing two Macs' memory
between it and oMLX without anyone having to manage it:

- before EXO starts a model, idle oMLX models on both Macs are unloaded;
- when oMLX then has no room, the EXO instance is deleted if it is idle.

EXO keeps an instance until told otherwise, so without the second half one
question to a big model would leave both Macs full until someone noticed.
Only instances llm-sidecar started are given back; one started from EXO's
own window is the user's.

EXO is started by the user, not from here: nothing on this Mac can start it
on the other one.
"""

from __future__ import annotations

import json
import logging
import time

import httpx

from . import config as config_mod
from . import hardware, local, macs, setup
from .config import Config
from .types import SidecarError

logger = logging.getLogger(__name__)

URL = "http://127.0.0.1:52415"
ADD = f"llm-sidecar local add exo {URL}"
# How long memory may take to show as free after a model was dropped.
SETTLE = 20.0


class ClusterError(SidecarError):
    """EXO is not in a state to run the model; the message says what to do."""
    http_status = 503


def server(config: Config) -> local.Server | None:
    """The declared EXO server. By name or port: asks nothing."""
    return next((s for s in local.servers(config)
                 if s.name == "exo" or s.url.endswith(":52415")), None)


def is_ours(model: str, config: Config) -> bool:
    srv = server(config)
    return srv is not None and model.startswith(local.model_id(srv, ""))


def why_not(config: Config) -> str:
    """"" when EXO can run a model across two Macs, else what to do."""
    srv = server(config)
    if srv is None:
        return ("EXO is not set up here. Open EXO on both Macs, then: " + ADD)
    state = local._get(srv, "/state", 5.0)
    if state is None:
        return "EXO is not running on this Mac. Open it here and on the other Mac"
    if len(state.get("nodeMemory") or {}) < 2:
        return ("EXO is running here but has not found the other Mac. Check that EXO is open "
                "there, that both run the same version, and that the cable is connected")
    return ""


def down(model: str, config: Config) -> ClusterError | None:
    """For a refused connection to EXO: the error to raise instead."""
    if not is_ours(model, config):
        return None
    return ClusterError(f"{model} needs EXO. {why_not(config) or 'EXO did not answer; try again'}.")


# ── sharing the memory ───────────────────────────────────────────────────


def _started() -> list[str]:
    try:
        data = json.loads((config_mod.CACHE_DIR / "exo-started.json").read_text(encoding="utf-8"))
        return [i for i in data if isinstance(i, str)] if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def _remember(ids: list[str]) -> None:
    # On disk, because `llm-sidecar ask` starts an instance and exits.
    try:
        config_mod.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (config_mod.CACHE_DIR / "exo-started.json").write_text(json.dumps(ids), encoding="utf-8")
    except OSError:
        logger.debug("could not record the EXO instance", exc_info=True)


def started(instance_ids: list[str]) -> None:
    _remember(list(dict.fromkeys([*_started(), *instance_ids])))


def make_room(config: Config) -> bool:
    """Unload what oMLX holds and is not using, on both Macs. True when
    something was dropped."""
    places = [s for s in local.servers(config) if server(config) != s]
    mac = macs.second(config)
    if mac is not None and mac.use == "auto":
        seen = macs._look_there(mac)
        if seen:
            places.append(seen[0].server)
    dropped = False
    for srv in places:
        view = macs.look(srv, 3.0)
        if view is None or view.busy:
            continue
        dropped = macs.unload_idle(view) or dropped
    return dropped


def give_back(config: Config) -> bool:
    """Delete the idle instances llm-sidecar started. True when one was."""
    mine, srv = _started(), server(config)
    if not mine or srv is None:
        return False
    if local._get(srv, "/state", 5.0) is None:
        return False
    instances, runners = local._exo_instances(srv)
    left, gone = [], []
    for inst in (i for rows in instances.values() for i in rows):
        if inst["id"] not in mine:
            continue
        # RunnerRunning is answering someone now.
        if any(runners.get(r) != "RunnerReady" for r in inst["runners"]):
            left.append(inst["id"])
            continue
        try:
            r = httpx.delete(f"{srv.url}/instance/{inst['id']}", headers=srv.headers, timeout=15.0)
            (gone if r.status_code == 200 else left).append(inst["id"])
        except httpx.HTTPError:
            left.append(inst["id"])
    _remember(left)
    deadline = time.time() + SETTLE
    while gone and time.time() < deadline:
        _, runners = local._exo_instances(srv)
        still = {r for rows in instances.values() for i in rows if i["id"] in gone for r in i["runners"]}
        if not still & set(runners):
            break
        time.sleep(1.0)
    if gone:
        logger.info("gave back the memory EXO held")
    return bool(gone)


def freed_for(error: Exception, model: str, config: Config) -> bool:
    """After a failed request: whether memory was given back to it, so that
    asking again is worth it."""
    if not local.is_server_model(model) or is_ours(model, config):
        return False
    full = macs._no_room(error) or getattr(error, "status", 0) == 503
    return full and give_back(config)


# ── downloading ──────────────────────────────────────────────────────────


def _downloads(srv: local.Server, repo: str) -> dict[str, tuple[str, float, str]]:
    """{node: (state, fraction done, error)} for one model."""
    out = {}
    state = local._get(srv, "/state", 5.0) or {}
    for node, rows in (state.get("downloads") or {}).items():
        for wrapped in rows or []:
            kind, d = next(iter(wrapped.items()), ("", {}))
            shard = next(iter((d.get("shardMetadata") or {}).values()), {})
            if (shard.get("modelCard") or {}).get("modelId") != repo:
                continue
            p = d.get("downloadProgress") or {}
            total = (p.get("total") or {}).get("inBytes") or 0
            done = (p.get("downloaded") or {}).get("inBytes") or 0
            out[node] = (kind, done / total if total else 0.0, d.get("errorMessage") or "")
    return out


def _shards(srv: local.Server, repo: str) -> dict[str, dict]:
    """{node: its part of the model}, from EXO's first workable placement."""
    for p in local._exo_previews(srv, repo):
        inst = next(iter((p.get("instance") or {}).values()), None)
        a = (inst or {}).get("shardAssignments") or {}
        if not p.get("error") and a.get("nodeToRunner"):
            return {node: a["runnerToShard"][runner] for node, runner in a["nodeToRunner"].items()}
    return {}


def fetch(repo: str, config: Config, ui, poll: float = 3.0) -> bool:
    """Have EXO download each Mac's part of a model."""
    srv = server(config)
    problem = why_not(config)
    if problem or srv is None:
        ui.say(setup.BAD, f"{repo}: {problem}")
        return False
    known = {m.get("id") for m in (local._get(srv, "/v1/models", 10.0) or {}).get("data") or []}
    if repo not in known:
        # Not in EXO's own catalogue: it reads the model's card from
        # Hugging Face and tells the other Mac.
        r = httpx.post(f"{srv.url}/models/add", json={"model_id": repo}, headers=srv.headers, timeout=60.0)
        if r.status_code != 200:
            ui.say(setup.BAD, f"EXO cannot use {repo}: {r.text[:200]}")
            return False
    shards = _shards(srv, repo)
    if not shards and make_room(config):
        shards = _wait_for_room(srv, repo)
    if not shards:
        why = next((p["error"] for p in local._exo_previews(srv, repo) if p.get("error")), "no placement")
        ui.say(setup.BAD, f"EXO has no room for {repo} now ({why}). Close other apps on both Macs")
        return False
    for node, shard in shards.items():
        r = httpx.post(f"{srv.url}/download/start", headers=srv.headers, timeout=30.0,
                       json={"targetNodeId": node, "shardMetadata": shard})
        if r.status_code != 200:
            ui.say(setup.BAD, f"EXO did not start the download: {r.text[:200]}")
            return False
    ui.say(setup.INFO, f"EXO is downloading {repo} on {len(shards)} Macs. Ctrl-C stops watching, "
                       "not the download")
    told, missed = -0.1, 0
    while True:
        now = {n: s for n, s in _downloads(srv, repo).items() if n in shards}
        failed = next((s for s in now.values() if s[0] == "DownloadFailed"), None)
        if failed:
            ui.say(setup.BAD, f"{repo}: the download failed. {failed[2]}".rstrip())
            return False
        if len(now) == len(shards) and all(s[0] == "DownloadCompleted" for s in now.values()):
            return True
        missed = 0 if now else missed + 1
        if missed > 20:
            ui.say(setup.WARN, "EXO stopped reporting the download; it may still be running")
            return False
        done = sum(1.0 if s[0] == "DownloadCompleted" else s[1] for s in now.values()) / len(shards)
        if done - told >= 0.1:
            ui.say(setup.INFO, f"{repo} {done * 100:.0f}%")
            told = done
        time.sleep(poll)


def _wait_for_room(srv: local.Server, repo: str) -> dict[str, dict]:
    deadline = time.time() + SETTLE
    while time.time() < deadline:
        shards = _shards(srv, repo)
        if shards:
            return shards
        time.sleep(1.0)
    return {}


def memory(config: Config) -> float | None:
    """GiB EXO's machines can give a model in all, None when unknown."""
    srv = server(config)
    nodes = ((local._get(srv, "/state", 5.0) or {}).get("nodeMemory") or {}) if srv else {}
    totals = [((m.get("ramTotal") or {}).get("inBytes") or 0) / hardware.GIB for m in nodes.values()]
    return sum(hardware.usable_gib({"total_ram_gib": t}) or 0 for t in totals if t) if len(totals) > 1 else None
