"""`llm-sidecar mac choose`: pick models once, for both Macs together.

The question a person can answer is "which models do I want". Which Mac each
belongs on follows from its size, so that is worked out here:

  either   fits each Mac: put on both, so either can answer at full speed
  here     fits this Mac only
  there    fits the second Mac only (the two need not have the same memory)
  both     fits neither, but would fit in the two together

`both` is EXO, which splits a model across the two (cluster.py). That is
slower than running one whole, so it is only for models with no other way to
run, and automatic routing uses them for the powerful tier alone.

What was chosen is remembered (config chosen_models) and is what automatic
routing prefers from then on. Nothing is downloaded without a yes. Here a
download is llm-sidecar's own `pull`; there, oMLX is asked to fetch it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import httpx

from . import cluster, hardware, local, macs, pull, setup
from .config import Config
from .types import ModelInfo

GIB = hardware.GIB
EITHER, HERE, THERE, BOTH, NONE = "either", "here", "there", "both", "none"
WHERE = {EITHER: "on both Macs", HERE: "on this Mac", THERE: "on the other Mac",
         BOTH: "split across both Macs, with EXO", NONE: "too big for both together"}

# (repo, GiB on disk, why), beyond setup.MLX_SUGGESTIONS. Measured on two
# M3 Max with 36 GB: docs/local-model-benchmarks.md.
SUGGESTIONS = [
    ("mlx-community/Qwen4-35B-A3B-oQ4e-mtp", 33.0, "the pick for coding agents and long documents, "
                                                   "with oMLX; ~90-125 tok/s on an M3 Max"),
    ("mlx-community/Qwen3-Coder-Next-4bit", 42.0, "a bigger coder; ~46 tok/s split across two M3 Max"),
]


@dataclass
class Budget:
    """Memory each Mac can give a model, in GiB. None where it is unknown."""
    here: float | None
    there: float | None


@dataclass
class Choice:
    repo: str
    size_gib: float                     # on disk
    memory_gib: float                   # with room for context
    where: str
    why: str = ""
    have: set[str] = field(default_factory=set)     # {"here", "there", "both"}

    @property
    def missing(self) -> list[str]:
        want = {EITHER: (HERE, THERE), HERE: (HERE,), THERE: (THERE,),
                BOTH: (BOTH,)}.get(self.where, ())
        return [w for w in want if w not in self.have]


def place(memory_gib: float, b: Budget) -> str:
    here = b.here is not None and memory_gib <= b.here
    there = b.there is not None and memory_gib <= b.there
    if here and there:
        return EITHER
    if here or there:
        return HERE if here else THERE
    if b.here is not None and b.there is not None and memory_gib <= b.here + b.there:
        return BOTH
    return NONE


def _admin(srv: local.Server, method: str, path: str, body: dict | None = None,
           timeout: float = 10.0) -> dict | None:
    """oMLX's admin API, which takes the main API key. None on any failure."""
    try:
        r = httpx.request(method, f"{srv.url}/admin/api{path}", json=body, headers=srv.headers,
                          timeout=timeout, trust_env=False)
        data = r.json() if r.status_code == 200 else None
        return data if isinstance(data, dict) else None
    except (httpx.HTTPError, ValueError):
        return None


def budget(there: local.Server | None) -> Budget:
    total = None
    if there is not None:
        s = _admin(there, "GET", "/global-settings") or {}
        total = ((s.get("system") or {}).get("total_memory_bytes") or 0) / GIB or None
    return Budget(hardware.usable_gib(),
                  hardware.usable_gib({"total_ram_gib": total}) if total else None)


def tight(c: Choice, here: macs.View | None, there: macs.View | None) -> str:
    """"" when a Mac has room for this model now, else a sentence. A model is
    placed by what the Macs have; this is about what other apps left of it."""
    views = {HERE: here, THERE: there}
    asked = [v for side, v in views.items() if v is not None and c.where in (EITHER, side)]
    need = c.memory_gib * GIB
    if not asked or any(v.free >= need for v in asked):
        return ""
    now = " and ".join(f"{v.free / GIB:.0f} GiB {where}" for v, where in (
        (here, "here"), (there, "there")) if v is not None)
    return f"{c.repo} needs about {c.memory_gib:.0f} GiB and there is {now} now, with what else is open"


def _choice(repo: str, size_gib: float, b: Budget, have: dict[str, set[str]],
            why: str = "", measured: float = 0.0) -> Choice:
    resident = measured or macs.known_memory(repo) / GIB or size_gib
    need = hardware.requirement_gib(int(resident * GIB))
    return Choice(repo, size_gib, round(need, 1), place(need, b), why,
                  {side for side, tails in have.items() if macs._tail(repo) in tails})


def options(config: Config, there: local.Server | None, b: Budget) -> list[Choice]:
    """What to offer: what either Mac already has, then the suggestions."""
    srv = macs.here(config)
    exo = cluster.server(config)
    rows = {HERE: (local.listing(srv) if srv else None) or [],
            THERE: (local.listing(there) if there else None) or [],
            BOTH: (local.listing(exo) if exo else None) or []}
    rows = {side: [r for r in rs if r["kind"] == "chat"] for side, rs in rows.items()}
    have = {side: {macs._tail(r["name"]) for r in rs} for side, rs in rows.items()}
    out: dict[str, Choice] = {}
    for name, gib, why in [*SUGGESTIONS, *setup.MLX_SUGGESTIONS]:
        out[macs._tail(name)] = _choice(name, gib, b, have, why)
    for rs in rows.values():
        for r in rs:
            # oMLX names a cached repo org--name; without the org there is
            # no repo to fetch for the other Mac.
            repo = r["name"].replace("--", "/", 1)
            measured = 0.0 if r["size_estimated"] else r["size_bytes"] / GIB
            seen = out.get(macs._tail(repo))
            if seen is not None:
                if measured:
                    out[macs._tail(repo)] = _choice(seen.repo, seen.size_gib, b, have, seen.why, measured)
            else:
                out[macs._tail(repo)] = _choice(repo, r["size_bytes"] / GIB, b, have,
                                                "already downloaded", measured)
    order = {EITHER: 0, HERE: 1, THERE: 1, BOTH: 2, NONE: 3}
    return sorted(out.values(), key=lambda c: (order[c.where], -c.memory_gib))


def lookup(repo: str, config: Config, there: local.Server | None, b: Budget) -> Choice | str:
    """Any Hugging Face MLX repo, or a sentence on why it cannot be used."""
    known = next((c for c in options(config, there, b)
                  if repo in (c.repo, c.repo.split("/")[-1])), None)
    if known:
        return known
    info = pull.lookup_hf(repo) if "/" in repo else None
    if info is None:
        return f"{repo}: not a public Hugging Face repo (give org/name)."
    if not info["mlx"]:
        return f"{repo}: not an MLX build, which is what oMLX runs. Look for one under mlx-community/."
    return _choice(repo, info["size_bytes"] / GIB, b, {})


# ── downloading ──────────────────────────────────────────────────────────


def _fetch_here(c: Choice, config: Config, ui) -> bool:
    p = pull.plan(c.repo, config)
    if p.problem or not p.command:
        ui.say(setup.BAD, p.problem or f"{c.repo} cannot be downloaded here")
        return False
    # Memory was judged above, against what is known of the model; the disk
    # was not.
    free = pull.free_gib(p.where) if p.where else None
    if free is not None and free < c.size_gib + pull.DISK_MARGIN_GIB:
        ui.say(setup.BAD, f"not enough disk here for {c.repo}: {c.size_gib:.0f} GiB, {free:.0f} GiB free")
        return False
    if not ui.run(p.command):
        ui.say(setup.BAD, f"{c.repo}: the download here did not finish. Running this again resumes it")
        return False
    return pull._appear(p, config, ui) is not None


def _fetch_there(c: Choice, there: local.Server, ui, poll: float = 3.0) -> bool:
    """Have the second Mac's oMLX download it. The download is that Mac's
    own: stopping this command does not stop it."""
    def task() -> dict | None:
        rows = (_admin(there, "GET", "/hf/tasks") or {}).get("tasks") or []
        return next((t for t in reversed(rows) if t.get("repo_id") == c.repo), None)

    running = task()
    if not running or running.get("status") not in ("pending", "downloading"):
        if _admin(there, "POST", "/hf/download", {"repo_id": c.repo}, 30.0) is None:
            ui.say(setup.BAD, f"{there.name} did not start the download of {c.repo}. Its oMLX must "
                              "accept the main API key; or download it on that Mac")
            return False
    ui.say(setup.INFO, f"{there.name} is downloading {c.repo}. Ctrl-C stops watching, not the download")
    told, missed = -10.0, 0
    while True:
        t = task()
        if t is None:
            missed += 1
            if missed > 10:
                ui.say(setup.WARN, f"{there.name} stopped answering; its download may still be running")
                return False
        else:
            missed = 0
            if t["status"] == "completed":
                return True
            if t["status"] in ("failed", "cancelled"):
                ui.say(setup.BAD, f"{there.name}: {c.repo} {t['status']}. {t.get('error') or ''}".rstrip())
                return False
            done = float(t.get("progress") or 0)
            if done - told >= 10:
                ui.say(setup.INFO, f"{there.name}: {c.repo} {done:.0f}%")
                told = done
        time.sleep(poll)


def fetch(chosen: list[Choice], config: Config, there: local.Server | None, ui) -> bool:
    """Download what is missing, after one yes for all of it."""
    todo = [(c, side) for c in chosen for side in c.missing]
    if not todo:
        return True
    name = there.name if there else macs.DEFAULT_NAME
    to = {HERE: "to this Mac", THERE: f"to {name}", BOTH: "split between the two, by EXO"}
    for c, side in todo:
        ui.out(f"      {c.repo}   {c.size_gib:.1f} GiB   {to[side]}")
    total = {side: sum(c.size_gib for c, s in todo if s == side) for side in to}
    size = " and ".join(f"{gib:.0f} GiB {where}" for side, where in (
        (HERE, "here"), (THERE, f"on {name}"), (BOTH, "split between the two")) if (gib := total[side]))
    if not ui.confirm(f"Download {size}?", True, "llm-sidecar mac choose " + " ".join(
            dict.fromkeys(c.repo for c, _ in todo))):
        return False
    ok = True
    # There first: it goes on by itself if this one is interrupted.
    for c, side in sorted(todo, key=lambda t: t[1] != THERE):
        if side == BOTH:
            ok = cluster.fetch(c.repo, config, ui) and ok
            continue
        if side == THERE and there is None:
            ok = False
            continue
        ok = (_fetch_there(c, there, ui) if side == THERE else _fetch_here(c, config, ui)) and ok
    return ok


# ── afterwards ───────────────────────────────────────────────────────────


def preferred(models: list[ModelInfo], config: Config) -> list[ModelInfo]:
    """The chosen ones among these, or all of them when none is there: a
    choice that is not downloaded must not leave a request with nothing."""
    tails = {macs._tail(r) for r in config.chosen_models or []}
    return [m for m in models if macs._tail(m.id) in tails] or models


def split_last(ids: list[str], config: Config, tier: str | None) -> list[str]:
    """Models split across both Macs go last, except for the powerful tier:
    they are slower, and starting one empties both Macs of the others."""
    if not config.chosen_models or tier == "powerful":
        return ids
    return sorted(ids, key=lambda i: cluster.is_ours(i, config))


def only_there(config: Config, here: list[ModelInfo]) -> list[ModelInfo]:
    """Chosen models that only the second Mac has, so automatic routing can
    reach them. Models that were not chosen have to be named."""
    if not config.chosen_models:
        return []
    return [m for m in macs.models(config, {macs._tail(m.id) for m in here})
            if macs._tail(m.id) in {macs._tail(r) for r in config.chosen_models}]


def run(config: Config, names: list[str], ui, save) -> int:
    """The command. `save(config)` stores chosen_models."""
    mac = macs.second(config)
    there = None
    if mac is not None and mac.use != "off":
        d = macs.diagnose(config)
        ui.say(setup.OK if d["state"] == "ready" else setup.WARN, d["message"])
        if d["state"] == "ready":
            there = macs._server(mac, d["address"])
    elif mac is None:
        ui.say(setup.INFO, "no second Mac is set up, so this is for this Mac alone: llm-sidecar mac")
    b = budget(there)
    if there is not None and b.there is None:
        ui.say(setup.WARN, f"{there.name} did not say how much memory it has; its key must be oMLX's main key")
    if b.here:
        ui.say(setup.INFO, f"for models: {b.here:.0f} GiB here"
               + (f", {b.there:.0f} GiB on {there.name}, {b.here + b.there:.0f} GiB together"
                  if b.there and there else ""))

    if not names:
        rows = [c for c in options(config, there, b) if c.where != NONE]
        if not rows:
            ui.say(setup.BAD, "nothing to offer for these machines")
            return 1
        width = max(len(c.repo) for c in rows)
        ui.out("")
        for i, c in enumerate(rows, 1):
            got = {frozenset((HERE, THERE)): "on both", frozenset((HERE,)): "here",
                   frozenset((THERE,)): "there", frozenset((BOTH,)): "split"}.get(frozenset(c.have), "")
            ui.out(f"  {i:>2}. {c.repo:<{width}} {c.size_gib:5.1f}G  runs {WHERE[c.where]}"
                   + (f"  [have: {got}]" if got else ""))
            if c.why:
                ui.out(f"      {c.why}")
        if ui.mode != "ask":
            ui.out("\n  llm-sidecar mac choose <model> [<model> …]")
            return 0
        ui.out("\n    Numbers, or any Hugging Face MLX repo (org/name), separated by spaces.")
        try:
            raw = ui.read("    Which ones? ").replace(",", " ").split()
        except EOFError:
            raw = []
        names = [rows[int(n) - 1].repo if n.isdigit() and 0 < int(n) <= len(rows) else n for n in raw]
        if not names:
            ui.say(setup.INFO, "nothing chosen, nothing changed")
            return 1

    chosen, bad = [], False
    for n in dict.fromkeys(names):
        c = lookup(pull._clean(n), config, there, b)
        if isinstance(c, str):
            ui.say(setup.BAD, c)
            bad = True
            continue
        problem = WHERE[NONE] if c.where == NONE else cluster.why_not(config) if c.where == BOTH else ""
        if problem:
            ui.say(setup.BAD, f"{c.repo} needs about {c.memory_gib:.0f} GiB"
                   + (", too much for either Mac alone. " if c.where == BOTH else ": ") + problem)
            bad = True
            continue
        ui.say(setup.OK, f"{c.repo}: {WHERE[c.where]}")
        chosen.append(c)
    if not chosen:
        return 1
    srv = macs.here(config)
    views = [macs.look(s, 3.0) if s else None for s in (srv, there)]
    for c in chosen:
        full = tight(c, *views)
        if full:
            ui.say(setup.WARN, full + (". To have the two Macs share it at such times: "
                                       f"llm-sidecar mac split {c.repo}" if there else ""))
    done = fetch(chosen, config, there, ui)
    config.chosen_models = [c.repo for c in chosen]
    save(config)
    if done:
        ui.say(setup.OK, "ready. Requests now choose between these by themselves; "
                         "--model or a locked tier still overrides")
    else:
        ui.say(setup.WARN, "your choice is saved, but not everything is downloaded. "
                           "Run the same command again to finish")
    return 0 if done and not bad else 1
