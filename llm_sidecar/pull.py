"""`llm-sidecar pull`: fetch a model with whichever runtime will run it.

A model has three possible homes and a name does not say which. An Ollama
tag (`qwen3.6:35b`) goes through `ollama pull`. A Hugging Face repo is
either an MLX build, which goes into the Hugging Face cache that oMLX and
mlx-lm read, or a GGUF build, which Ollama can pull straight from the hub.
This works out which, and before anything is downloaded says how large it
is, whether there is disk for it and whether it will fit in memory.

Nothing is downloaded without a yes. The download is the runtime's own
command, shown before it runs, so a pull that stops half way is resumed by
running it again.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import httpx

from . import hardware, local
from .config import Config

HF_API = "https://huggingface.co/api/models"
OLLAMA_REGISTRY = "https://registry.ollama.ai/v2"
# Kept free on the disk after a download. A model that fills the disk takes
# the machine's swap with it.
DISK_MARGIN_GIB = 5.0
# The quantisation to take from a GGUF repo when none is named: the usual
# default, and what an Ollama tag without a suffix is.
GGUF_DEFAULT = "Q4_K_M"


@dataclass
class Plan:
    name: str                    # as given
    kind: str                    # ollama | gguf | mlx | none
    target: str = ""             # what the command downloads
    command: list[str] | None = None
    size_bytes: int = 0          # 0 when it could not be found out
    where: Path | None = None    # the folder it lands in, for the disk check
    problem: str = ""            # why there is no command


def _clean(name: str) -> str:
    n = name.strip()
    for prefix in ("https://huggingface.co/", "http://huggingface.co/", "hf.co/", "ollama/"):
        if n.startswith(prefix):
            n = n[len(prefix):]
    return n.strip("/")


def lookup_hf(repo: str) -> dict | None:
    """Sizes and formats of a Hugging Face repo, or None when there is no
    such public repo. The hub's public listing: no account, no token."""
    try:
        r = httpx.get(f"{HF_API}/{repo}", params={"blobs": "true"}, timeout=20.0,
                      follow_redirects=True)
    except httpx.HTTPError:
        return None
    if r.status_code != 200:
        return None        # 401 is how the hub answers for a repo that is not there
    data = r.json()
    files = {s.get("rfilename", ""): int(s.get("size") or 0) for s in data.get("siblings") or []}
    tags = set(data.get("tags") or [])
    gguf = {f: size for f, size in files.items() if f.lower().endswith(".gguf")}
    return {
        "size_bytes": sum(files.values()),
        "mlx": "mlx" in tags or data.get("library_name") == "mlx",
        "gguf": gguf,
        "gated": bool(data.get("gated")),
    }


def lookup_ollama(tag: str) -> int | None:
    """Download size of an Ollama model, or None when the registry has no
    such tag."""
    name, _, version = tag.partition(":")
    if "/" not in name:
        name = f"library/{name}"
    try:
        r = httpx.get(f"{OLLAMA_REGISTRY}/{name}/manifests/{version or 'latest'}", timeout=20.0,
                      headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json"})
    except httpx.HTTPError:
        return None
    if r.status_code != 200:
        return None
    return sum(int(layer.get("size") or 0) for layer in r.json().get("layers") or [])


def _hf_cache() -> Path:
    if os.getenv("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    return Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"


def _ollama_dir() -> Path:
    return Path(os.getenv("OLLAMA_MODELS", Path.home() / ".ollama" / "models"))


def _gguf_file(files: dict[str, int], quant: str) -> tuple[str, int] | None:
    wanted = (quant or GGUF_DEFAULT).lower()
    for f, size in sorted(files.items()):
        if wanted in f.lower():
            return f, size
    if quant:
        return None
    return next(iter(sorted(files.items())), None)


def plan(name: str, cfg: Config) -> Plan:
    """Work out what `name` is and how it would be fetched. Looks things
    up; downloads nothing."""
    from . import setup

    target = _clean(name)
    have_ollama = bool(shutil.which("ollama"))

    if "/" in target:
        repo, _, quant = target.partition(":")
        info = lookup_hf(repo)
        if info is None:
            # `user/model` is also how Ollama names a community model.
            size = lookup_ollama(target) if have_ollama else None
            if size is not None:
                return Plan(name, "ollama", target, ["ollama", "pull", target], size, _ollama_dir())
            return Plan(name, "none", target, problem=(
                f"{repo} is not a public Hugging Face repo. Check the name; for a private or "
                "gated one, log in first: hf auth login"))
        if info["gguf"] and not info["mlx"]:
            found = _gguf_file(info["gguf"], quant)
            if found is None:
                have = ", ".join(sorted({f.rsplit(".", 1)[0].rsplit("-", 1)[-1]
                                         for f in info["gguf"]}))
                return Plan(name, "none", target, problem=f"{repo} has no {quant} build. It has: {have}")
            quant = quant or (GGUF_DEFAULT if GGUF_DEFAULT.lower() in found[0].lower() else "")
            ref = f"hf.co/{repo}" + (f":{quant}" if quant else "")
            if not have_ollama:
                return Plan(name, "gguf", ref, size_bytes=found[1], problem=(
                    "This is a GGUF build, which Ollama or llama.cpp runs, and Ollama is not "
                    f"installed. Install it (brew install ollama), or serve the file with "
                    f"llama.cpp: llama-server -hf {repo}" + (f":{quant}" if quant else "")))
            return Plan(name, "gguf", ref, ["ollama", "pull", ref], found[1], _ollama_dir())
        if not info["mlx"]:
            return Plan(name, "none", target, size_bytes=info["size_bytes"], problem=(
                f"{repo} is neither an MLX nor a GGUF build, so no local runtime here can load "
                "it as it is. Look for a converted copy: mlx-community/… on Apple Silicon, "
                "or a …-GGUF repo for Ollama."))
        if not setup._apple_silicon():
            return Plan(name, "mlx", repo, size_bytes=info["size_bytes"], problem=(
                "This is an MLX build, which runs on Apple Silicon only. Look for a GGUF "
                "build of the same model for Ollama."))
        cmd = setup._hf_download(repo)
        if cmd is None:
            return Plan(name, "mlx", repo, size_bytes=info["size_bytes"], problem=(
                "Nothing here can download from Hugging Face. Install its tool: "
                "pipx install 'huggingface_hub[cli]'"))
        return Plan(name, "mlx", repo, cmd, info["size_bytes"], _hf_cache())

    size = lookup_ollama(target)
    if size is None:
        return Plan(name, "none", target, problem=(
            f"Ollama's library has no model {target!r}. For a Hugging Face model give the "
            "whole repo, e.g. mlx-community/Qwen3.6-35B-A3B-4bit"))
    if not have_ollama:
        return Plan(name, "ollama", target, size_bytes=size, problem=(
            "This is an Ollama model and Ollama is not installed: brew install ollama"))
    return Plan(name, "ollama", target, ["ollama", "pull", target], size, _ollama_dir())


def installed(p: Plan, cfg: Config) -> str | None:
    """The id this model has here already, or None."""
    if p.kind in ("ollama", "gguf"):
        from . import catalogue
        want = p.target if ":" in p.target else f"{p.target}:latest"
        for m in catalogue.ollama_models_raw(cfg):
            if m.get("name") in (p.target, want):
                return f"ollama/{m['name']}"
        return None
    if p.kind == "mlx":
        # oMLX names a cached repo org--name; mlx-lm keeps org/name.
        names = {p.target, p.target.replace("/", "--")}
        for row in local.models_raw(cfg):
            if row["name"] in names:
                return row["id"]
    return None


def free_gib(where: Path) -> float | None:
    """Free space on the disk `where` is, or will be, on."""
    path = where
    while not path.exists() and path != path.parent:
        path = path.parent
    try:
        return shutil.disk_usage(path).free / hardware.GIB
    except OSError:
        return None


def check(p: Plan, hw: dict | None = None) -> tuple[str, list[str]]:
    """("ok" | "warn" | "stop", reasons) for a plan that has a command."""
    notes, level = [], "ok"
    gib = p.size_bytes / hardware.GIB
    if not p.size_bytes:
        return "warn", ["its size could not be found out, so disk and memory were not checked"]
    free = free_gib(p.where) if p.where else None
    if free is not None and free < gib + DISK_MARGIN_GIB:
        return "stop", [f"not enough disk: it is {gib:.1f} GiB and {free:.1f} GiB is free "
                        f"(with {DISK_MARGIN_GIB:.0f} GiB kept spare)"]
    a = hardware.assess(p.size_bytes, hw if hw is not None else hardware.probe())
    if a["verdict"] == "too_big":
        level = "stop"
        notes.append(f"too big for this machine: it needs about {a['needs_gib']:.0f} GiB of "
                     f"memory and about {a['usable_gib']:.0f} GiB is usable")
    elif a["verdict"] == "tight":
        level = "warn"
        notes.append(f"tight on this machine: it needs about {a['needs_gib']:.0f} GiB of "
                     f"about {a['usable_gib']:.0f} GiB usable, so close other apps when using it")
    return level, notes


def _appear(p: Plan, cfg: Config, ui) -> str | None:
    """After an MLX download: get a server to list it, and return its id."""
    from . import setup

    found = installed(p, cfg)
    if found:
        return found
    servers = local.servers(cfg)
    if not servers:
        ui.say(setup.INFO, "it is in the Hugging Face cache, and no local server is set up to "
                           "serve it yet: llm-sidecar setup")
        return None
    omlx = next((s for s in servers if s.url == setup._omlx_url()), None)
    if omlx and shutil.which("omlx"):
        # oMLX reads its model folders when it starts and not again.
        busy = [r["name"] for r in local.models_raw(cfg) if r["loaded"] and r["server"] == omlx.name]
        ui.say(setup.INFO, "oMLX lists new models when it starts"
               + (f"; restarting unloads {', '.join(busy)}" if busy else ""))
        if ui.confirm("Restart oMLX now?", not busy, "omlx restart"):
            if ui.run(["omlx", "restart"]) and setup._wait_for(omlx.url, 90):
                return installed(p, cfg)
            ui.say(setup.WARN, "oMLX did not come back in 90 s: omlx diagnose")
        return None
    ui.say(setup.INFO, "it is in the Hugging Face cache; restart your server and it will be "
                       "listed: llm-sidecar local")
    return None


def run(name: str, cfg: Config, ui, force: bool = False) -> int:
    """Plan, check, ask, download, and say what the model is called here."""
    from . import setup

    p = plan(name, cfg)
    if p.problem:
        ui.say(setup.BAD, p.problem)
        return 1
    have = installed(p, cfg)
    if have:
        ui.say(setup.OK, f"already here: {have}")
        return 0

    size = f"{p.size_bytes / hardware.GIB:.1f} GiB" if p.size_bytes else "size unknown"
    kind = {"ollama": "Ollama model", "gguf": "GGUF build, through Ollama",
            "mlx": "MLX build, into the Hugging Face cache"}[p.kind]
    ui.say(setup.INFO, f"{p.target} · {size} · {kind}")
    level, notes = check(p)
    for n in notes:
        ui.say(setup.BAD if level == "stop" else setup.WARN, n)
    if level == "stop" and not force:
        ui.out("      --force downloads it anyway")
        return 1
    if not ui.confirm(f"Download it ({size})?", True, " ".join(p.command)):
        return 1
    if not ui.run(p.command):
        ui.say(setup.BAD, "the download did not finish. Running the same command again resumes it")
        return 1

    found = installed(p, cfg) if p.kind != "mlx" else _appear(p, cfg, ui)
    if found:
        ui.say(setup.OK, f"ready: {found}")
        ui.out(f'      llm-sidecar ask --model {found} "hello"')
        ui.out(f"      llm-sidecar bench {found}")
    else:
        ui.say(setup.OK, "downloaded")
    return 0


def suggestions(cfg: Config, hw: dict | None = None) -> list[dict]:
    """What is worth pulling on this machine, for the runtimes it has."""
    from . import setup

    hw = hw if hw is not None else hardware.probe()
    out = []
    if shutil.which("ollama"):
        out += [{**r, "runtime": "Ollama"} for r in hardware.suggest(hw)]
    if setup._apple_silicon() and (local.servers(cfg) or shutil.which("omlx")):
        for name, gib, why in setup.MLX_SUGGESTIONS:
            a = hardware.assess(int(gib * hardware.GIB), hw)
            if a["verdict"] in ("fits", "tight"):
                out.append({"name": name, "size_gib": gib, "why": why, "runtime": "MLX", **a})
    out.sort(key=lambda r: -r["size_gib"])
    return out
