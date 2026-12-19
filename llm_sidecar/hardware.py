"""Hardware awareness — will this local model actually run well here?

Ollama will happily load a model that doesn't fit, then spill to swap and
crawl at a rate that looks like a hang. Being *installed* is not the same as
being *usable*, and the difference is invisible until you're 90 seconds into
a call that should have taken three.

So we do the arithmetic up front: how much memory the machine really has to
give, how much the model needs at the context you intend to use, and whether
the gap is comfortable. Apple Silicon is treated specially because unified
memory means the GPU draws from the same pool as everything else.

Deliberately dependency-free — no psutil, no GPUtil. `sysctl` and
`/proc/meminfo` are always there, and a missing reading degrades to "unknown"
rather than a crash.
"""

from __future__ import annotations

import logging
import platform
import re
import subprocess

from .config import Config
from .types import ModelInfo

logger = logging.getLogger("llm_sidecar.hardware")

GIB = 1024 ** 3

# Rough KV-cache cost per 1k tokens of context, in GiB. Varies by
# architecture; this is a middle-of-the-road figure good enough to tell "fits
# easily" from "will swap", which is the only question being asked.
KV_GIB_PER_1K_CTX = 0.13

# Leave this much for the OS, the editor, the browser. Loading a model that
# fits only if nothing else is running is not "fitting".
HEADROOM_GIB = 3.0


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=3).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def probe() -> dict:
    """What this machine has. Missing values come back as None."""
    system = platform.system()
    info = {
        "system": system,
        "arch": platform.machine(),
        "total_ram_gib": None,
        "available_ram_gib": None,
        "unified_memory": False,
        "chip": None,
    }

    if system == "Darwin":
        raw = _run(["sysctl", "-n", "hw.memsize"])
        if raw and raw.isdigit():
            info["total_ram_gib"] = round(int(raw) / GIB, 1)
        chip = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        info["chip"] = chip
        # Apple Silicon shares one memory pool between CPU and GPU, so the
        # whole figure is available to inference rather than a separate VRAM.
        info["unified_memory"] = platform.machine() == "arm64"

        # `vm_stat` pages are the only free-memory signal without psutil.
        vm = _run(["vm_stat"])
        if vm:
            page = 4096
            m = re.search(r"page size of (\d+) bytes", vm)
            if m:
                page = int(m.group(1))
            free = inactive = 0
            for line in vm.splitlines():
                if line.startswith("Pages free:"):
                    free = int(re.sub(r"\D", "", line) or 0)
                elif line.startswith("Pages inactive:"):
                    inactive = int(re.sub(r"\D", "", line) or 0)
            if free or inactive:
                info["available_ram_gib"] = round((free + inactive) * page / GIB, 1)

    elif system == "Linux":
        try:
            with open("/proc/meminfo") as f:
                mem = {}
                for line in f:
                    k, _, v = line.partition(":")
                    mem[k.strip()] = v.strip()
            if "MemTotal" in mem:
                info["total_ram_gib"] = round(int(mem["MemTotal"].split()[0]) / (1024 ** 2), 1)
            if "MemAvailable" in mem:
                info["available_ram_gib"] = round(int(mem["MemAvailable"].split()[0]) / (1024 ** 2), 1)
        except OSError:
            pass
        # Discrete NVIDIA card, if present — that's the real inference budget.
        smi = _run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        if smi and smi.split("\n")[0].strip().isdigit():
            info["vram_gib"] = round(int(smi.split("\n")[0].strip()) / 1024, 1)

    return info


def available_now_gib() -> float | None:
    """Memory that can be handed to a new allocation right now without
    pushing anything else into the compressor or swap.

    Not probe()'s free + inactive: on macOS inactive includes app memory that
    can only be reclaimed by compressing it, which is exactly how a 28 GiB
    image model starved this machine into a watchdog panic. This is what
    Activity Monitor calls the opposite of "Memory Used": total, minus wired,
    minus app memory (anonymous pages that are not purgeable), minus what the
    compressor already occupies. Cached files count as available, because
    the kernel drops them without writing anything.

    None where it cannot be read (not macOS, or vm_stat missing)."""
    system = platform.system()
    if system == "Linux":
        return probe().get("available_ram_gib")
    if system != "Darwin":
        return None
    raw = _run(["sysctl", "-n", "hw.memsize"])
    vm = _run(["vm_stat"])
    if not raw or not raw.isdigit() or not vm:
        return None
    page = 4096
    m = re.search(r"page size of (\d+) bytes", vm)
    if m:
        page = int(m.group(1))
    pages = {}
    for line in vm.splitlines():
        k, _, v = line.partition(":")
        digits = re.sub(r"\D", "", v)
        if digits:
            pages[k.strip().strip('"')] = int(digits)
    try:
        used = (pages["Pages wired down"]
                + max(0, pages["Anonymous pages"] - pages.get("Pages purgeable", 0))
                + pages.get("Pages occupied by compressor", 0))
    except KeyError:
        return None
    return round(max(0, int(raw) - used * page) / GIB, 1)


def usable_gib(hw: dict | None = None) -> float | None:
    """Memory we can realistically give a model, after headroom.

    `hw` is checked against None rather than falsiness: an empty dict is a
    caller saying "assume we know nothing about this machine", and quietly
    probing the real one instead would answer a different question."""
    if hw is None:
        hw = probe()
    budget = hw.get("vram_gib") or hw.get("total_ram_gib")
    if budget is None:
        return None
    return max(0.0, budget - HEADROOM_GIB)


def requirement_gib(size_bytes: int, context_tokens: int = 8000) -> float:
    """Weights plus KV cache at the intended context length."""
    return size_bytes / GIB + (context_tokens / 1000) * KV_GIB_PER_1K_CTX


def assess(size_bytes: int, hw: dict | None = None, context_tokens: int = 8000) -> dict:
    """Verdict for one model: fits / tight / too_big / unknown."""
    need = requirement_gib(size_bytes, context_tokens)
    have = usable_gib(hw)
    if have is None:
        return {"verdict": "unknown", "needs_gib": round(need, 1), "usable_gib": None}

    if need <= have * 0.6:
        verdict = "fits"
    elif need <= have:
        verdict = "tight"
    else:
        verdict = "too_big"
    return {
        "verdict": verdict,
        "needs_gib": round(need, 1),
        "usable_gib": round(have, 1),
        "headroom_gib": round(have - need, 1),
    }


def loaded_models(config: Config) -> set[str]:
    """Models Ollama currently holds in memory.

    Distinct from installed, and the distinction confuses people: `ollama list`
    shows what is on disk, `ollama ps` what is in RAM, and Ollama unloads a
    model roughly five minutes after its last use. Every installed model is
    usable — it just costs a load first, which for a 19 GB model is not
    nothing."""
    import httpx

    try:
        r = httpx.get(f"{config.ollama_host}/api/ps", timeout=2.0)
        if r.status_code != 200:
            return set()
        return {m["name"] for m in (r.json().get("models") or []) if m.get("name")}
    except Exception:
        return set()


def advise(config: Config, context_tokens: int = 8000) -> list[dict]:
    """Every installed local model (Ollama's, and those on the servers in
    local.py), scored against this machine.

    Ordered best-first: usable models by descending size (bigger reasons
    better, given it fits), then the ones that don't fit."""
    import httpx

    from . import local

    try:
        r = httpx.get(f"{config.ollama_host}/api/tags", timeout=2.0)
        raw = r.json().get("models") or [] if r.status_code == 200 else []
    except Exception:
        raw = []
    served = [m for m in local.models_raw(config) if m["kind"] == "chat"]
    if not raw and not served:
        return []

    hw = probe()
    loaded = loaded_models(config)
    rows = []
    for m in raw:
        name = m.get("name")
        if not name or name.startswith("sidecar-code-"):
            # The context-raised copies `llm-sidecar code` makes share
            # weights with a model already listed.
            continue
        size = m.get("size", 0)
        a = assess(size, hw, context_tokens)
        rows.append({
            "id": f"ollama/{name}",
            "name": name,
            "size_gib": round(size / GIB, 1),
            "parameter_size": (m.get("details") or {}).get("parameter_size", ""),
            "quantization": (m.get("details") or {}).get("quantization_level", ""),
            # In memory now, so it answers immediately rather than paying a
            # cold load first.
            "loaded": name in loaded,
            **a,
        })
    for m in served:
        rows.append({
            "id": m["id"],
            "name": m["name"],
            "server": m["server"],
            "size_gib": round(m["size_bytes"] / GIB, 1),
            # A server that lists ids and nothing else: the size is worked
            # out from the name (local.size_from_name) and must not be
            # shown as if it had been measured.
            "size_estimated": m["size_estimated"],
            "parameter_size": "",
            "quantization": "",
            "loaded": bool(m["loaded"]),
            **(assess(m["size_bytes"], hw, context_tokens) if m["size_bytes"]
               else {"verdict": "unknown", "needs_gib": 0.0, "usable_gib": usable_gib(hw)}),
            # A model on an EXO cluster is judged by EXO, which knows what
            # every machine in it has free; this one's memory is not the limit.
            **(local.cluster_fit(config, m) or {}),
        })

    rank = {"fits": 0, "tight": 1, "unknown": 2, "too_big": 3}
    rows.sort(key=lambda r: (rank[r["verdict"]], -r["size_gib"]))
    return rows


# Ollama models worth suggesting to someone with none, smallest first.
# Sizes are the default quantisation, in GiB, and approximate.
#
# Hardcoded lists rot — the OpenRouter one lost eight of nine entries in
# months. Ollama tags move far more slowly, but this is still a starting
# point rather than a ranking, and `ollama pull` will say if a tag has moved.
SUGGESTIONS = [
    ("llama3.2:1b", 1.3, "tiny; fine for the fast tier and bulk work"),
    ("llama3.2:3b", 2.0, "good speed/quality trade for summarising and classifying"),
    ("gpt-oss:20b", 14.0, "reasoning and tool use; fast, as only a fraction is active per token"),
    ("devstral-small-2", 15.0, "Mistral's coding agent model; the lightest good coder"),
    ("qwen3.6:27b", 18.5, "strong at coding and agents; dense, so steadier than it is fast"),
    ("north-mini-code-1.0", 19.0, "Cohere's coding agent model, 3B active; fast"),
    ("qwen3.6:35b", 23.0, "the strongest coder that fits 32-48 GB; 3B active, ~100 tok/s "
                          "on an M3 Max. The default for `llm-sidecar code`"),
]


def suggest(hw: dict | None = None, context_tokens: int = 8000) -> list[dict]:
    """Models worth pulling on this machine, best first.

    Answers the question the advisor could not: it scores what you have
    installed, which is no help when you have nothing."""
    hw = hw if hw is not None else probe()
    out = []
    for name, gib, why in SUGGESTIONS:
        a = assess(int(gib * GIB), hw, context_tokens)
        if a["verdict"] in ("fits", "tight"):
            out.append({"name": name, "size_gib": gib, "why": why, **a})
    out.sort(key=lambda r: -r["size_gib"])
    return out


def best_local(config: Config, context_tokens: int = 8000) -> ModelInfo | None:
    """The largest installed model that comfortably fits, if any."""
    for row in advise(config, context_tokens):
        if row["verdict"] == "fits":
            return ModelInfo(id=row["id"], name=f"{row['name']} (local)")
    return None
