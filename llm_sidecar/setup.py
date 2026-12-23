"""`llm-sidecar setup`: the questions a new install has to answer, in one
place, and `llm-sidecar doctor`: the same checks with no questions.

Installing the package is one line. Being able to use it took six more that
were scattered through the README: something to run models, a model that
fits this machine, an embedding model, a key or a subscription if you want
cloud, the service, and what to paste into the tool that will call it. Each
was easy and none was discoverable, and a `status` that says "local (fits):
none" does not say what to do next.

So each step here looks first and asks second:

  - what is already there is reported and not asked about
  - what is missing is offered with the exact command that will run, and
    the answer defaults to whichever choice is cheap to undo
  - anything declined is printed as the command to run later

Nothing is downloaded or installed without a yes. With no terminal to ask
(a script, CI) it does not wait for input: it reports, like `doctor`.
`--yes` takes every default.
"""

from __future__ import annotations

import getpass
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

from . import config as config_mod
from . import hardware, local
from .config import Config
from .types import SidecarError

SELF = [sys.executable, "-m", "llm_sidecar"]

# MLX builds worth suggesting to someone whose local server has no chat
# model, smallest first: (Hugging Face repo, GiB on disk, why). Every repo
# was checked to exist and all were run on an M3 Max 36 GB, where the speeds
# are from: docs/local-model-benchmarks.md. A starting point, like hardware.SUGGESTIONS.
MLX_SUGGESTIONS = [
    ("mlx-community/Qwen3.5-4B-4bit", 2.9, "the small one: labels, summaries, tools, pictures; not code. "
                                           "~95 tok/s on an M3 Max"),
    ("mlx-community/Qwen3.5-9B-4bit", 5.6, "the general-purpose choice for 16 GB; ~55 tok/s on an M3 Max"),
    ("mlx-community/gemma-4-26b-a4b-it-4bit", 14.3, "the all-rounder for 24 GB: a fraction is active, "
                                                    "~85 tok/s on an M3 Max"),
    ("mlx-community/Qwen3.8-27B-4bit", 15.0, "for hard jobs you leave running; as good as the bigger ones, "
                                             "but ~17 tok/s on an M3 Max"),
    ("mlx-community/Qwen3.6-35B-A3B-4bit", 19.0, "the best all-rounder for 32-48 GB: 3B active, "
                                                  "~115 tok/s on an M3 Max"),
]
# Offered, but not as the one to start with where a faster equal fits.
SLOW = {"mlx-community/Qwen3.8-27B-4bit"}
MLX_EMBED = ("mlx-community/embeddinggemma-300m-4bit", 0.2)
OLLAMA_EMBED = ("nomic-embed-text", 0.3)

OK, WARN, BAD, INFO = "✓", "!", "✗", "·"


class UI:
    """Everything that talks to the person, so a test can stand in for one.

    `mode` is "ask" (a terminal), "yes" (take the defaults) or "check"
    (report only: every question is answered no, and its command printed)."""

    def __init__(self, mode: str = "ask", out: Callable[[str], None] = print,
                 read: Callable[[str], str] = input,
                 secret: Callable[[str], str] = getpass.getpass,
                 runner: Callable[[list[str]], int] | None = None):
        self.mode, self.out, self.read, self.secret = mode, out, read, secret
        self.runner = runner or (lambda cmd: subprocess.call(cmd))
        self.later: list[str] = []      # commands declined, for the summary
        self.problems = 0

    def head(self, title: str) -> None:
        self.out(f"\n{title}")

    def say(self, mark: str, text: str) -> None:
        if mark == BAD:
            self.problems += 1
        self.out(f"  {mark} {text}")

    def confirm(self, question: str, default: bool, command: str | None = None) -> bool:
        """Yes or no. `command` is what a yes will run, shown before asking
        and kept for the summary when the answer is no."""
        if command:
            self.out(f"      {command}")
        if self.mode == "yes":
            answer = default
        elif self.mode == "check":
            answer = False
        else:
            hint = "Y/n" if default else "y/N"
            try:
                raw = self.read(f"    {question} [{hint}] ").strip().lower()
            except EOFError:
                raw = ""
            answer = default if not raw else raw in ("y", "yes")
        if not answer and command:
            self.later.append(command)
        return answer

    def choose(self, question: str, options: list[str], default: int = 0) -> int:
        """Index of the chosen option. Not asked outside a terminal."""
        if self.mode != "ask":
            return default
        for i, o in enumerate(options, 1):
            self.out(f"      {i}. {o}")
        try:
            raw = self.read(f"    {question} [{default + 1}] ").strip()
        except EOFError:
            raw = ""
        return int(raw) - 1 if raw.isdigit() and 1 <= int(raw) <= len(options) else default

    def run(self, cmd: list[str]) -> bool:
        try:
            return self.runner(cmd) == 0
        except OSError as e:
            self.say(WARN, f"could not run {cmd[0]}: {e}")
            return False


def _apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def _omlx_fits() -> bool:
    """oMLX needs Apple Silicon and macOS 15."""
    major = platform.mac_ver()[0].split(".")[0]
    return _apple_silicon() and major.isdigit() and int(major) >= 15


def _ollama_running(cfg: Config) -> bool:
    from . import code
    return code.ollama_version(cfg) is not None


def _hf_download(repo: str) -> list[str] | None:
    """The command that fetches a Hugging Face repo into the shared cache,
    which oMLX and mlx-lm both read. None when there is no way to run it."""
    for exe in ("hf", "huggingface-cli"):
        if shutil.which(exe):
            return [exe, "download", repo]
    if shutil.which("pipx"):
        return ["pipx", "run", "--spec", "huggingface_hub", "hf", "download", repo]
    return None


def _omlx_url() -> str:
    """Where oMLX listens: its own settings file, or its default."""
    try:
        s = json.loads((Path.home() / ".omlx" / "settings.json").read_text(encoding="utf-8"))["server"]
        return f"http://127.0.0.1:{int(s['port'])}"
    except (OSError, ValueError, KeyError, TypeError):
        return "http://127.0.0.1:8000"


def _wait_for(url: str, seconds: float) -> bool:
    srv = local.Server("probe", url)
    deadline = time.time() + seconds
    while time.time() < deadline:
        if local.listing(srv, timeout=1.0) is not None:
            return True
        time.sleep(1.0)
    return False


def _add_server(cfg: Config, name: str, url: str) -> str:
    """Add under `name`, or name2… if that is taken by another address."""
    servers = dict(cfg.local_servers)
    base, n = name, 2
    while name in servers:
        name, n = f"{base}{n}", n + 1
    servers[name] = url
    cfg.local_servers = servers
    return name


# ── the steps ────────────────────────────────────────────────────────────


def step_machine(ui: UI, cfg: Config) -> dict:
    hw = hardware.probe()
    ui.head("This machine")
    ram = hw.get("total_ram_gib")
    ui.say(INFO, f"{hw.get('chip') or hw['system']} · {ram or '?'} GiB"
                 + (" · unified memory" if hw.get("unified_memory") else ""))
    return hw


def step_runtime(ui: UI, cfg: Config) -> None:
    """Something that runs models: Ollama, or a server from local.py."""
    ui.head("Local models: what runs them")
    have = False

    if _ollama_running(cfg):
        ui.say(OK, f"Ollama is running at {cfg.ollama_host}")
        have = True
    elif shutil.which("ollama"):
        ui.say(WARN, "Ollama is installed but not running")
        start = ["brew", "services", "start", "ollama"] if shutil.which("brew") else ["ollama", "serve"]
        if start[0] == "brew" and ui.confirm("Start it now (and at login)?", True, " ".join(start)):
            have = ui.run(start) and _wait_ollama(cfg)
        elif start[0] != "brew":
            ui.later.append("ollama serve")

    for s in local.status(cfg):
        if s["running"]:
            ui.say(OK, f"{s['name']} is running at {s['url']} ({s['models']} chat model(s))")
            have = True
        else:
            ui.say(WARN, f"{s['name']} is added but not answering at {s['url']}")

    # Servers that answer on the usual ports and were never added. Asked one
    # by one: adding a server means prompts may be sent to it.
    declined: set[str] = set()
    for found in local.detect(cfg):
        if found["configured"]:
            continue
        cmd = f"llm-sidecar local add {found['name']} {found['url']}"
        ui.say(INFO, f"found a server at {found['url']} with {len(found['models'])} model(s)")
        if ui.confirm(f"Use it as '{found['name']}'?", True, cmd):
            name = _add_server(cfg, found["name"], found["url"])
            ui.say(OK, f"added {name}")
            have = True
        else:
            declined.add(found["url"])

    # oMLX installed, not running, and not on a port detect() looks at.
    declared = {s.url for s in local.servers(cfg)} | declined
    if shutil.which("omlx") and _omlx_url() not in declared \
            and local.listing(local.Server("omlx", _omlx_url()), timeout=1.0) is None:
        ui.say(INFO, "oMLX is installed but not running")
        # `omlx start` registers a login service; say so before the yes.
        if ui.confirm("Start it now, and at each login?", True, "omlx start"):
            # A cold start imports MLX and scans the model folders: 25 s
            # measured, so 30 was a coin toss.
            if ui.run(["omlx", "start"]) and _wait_for(_omlx_url(), 90):
                ui.say(OK, f"oMLX is up; added {_add_server(cfg, 'omlx', _omlx_url())}")
                have = True
            else:
                ui.say(WARN, "oMLX did not answer in 90 s. Try `omlx diagnose`, "
                             "then: llm-sidecar setup")
                return
        elif not have:
            # It is here and only needs starting: offering to install a
            # second runtime as well would be noise.
            ui.say(WARN, "nothing is running models yet. Start it, then: llm-sidecar setup")
            return
    elif shutil.which("omlx") and _omlx_url() not in declared:
        # Running on a port of its own.
        cmd = f"llm-sidecar local add omlx {_omlx_url()}"
        ui.say(INFO, f"oMLX is running at {_omlx_url()}")
        if ui.confirm("Use it?", True, cmd):
            ui.say(OK, f"added {_add_server(cfg, 'omlx', _omlx_url())}")
            have = True

    if have:
        if _ollama_running(cfg) and any(
                s["running"] and s["name"] == "omlx" for s in local.status(cfg)):
            ui.say(WARN, "Ollama and oMLX are both running. Neither sees the other's memory, "
                         "so large models can be refused: keep them in one of the two")
        return
    ui.say(WARN, "nothing here can run a model yet")
    if not shutil.which("brew"):
        ui.say(INFO, "install Ollama from https://ollama.com/download, then run this again")
        ui.later.append("install Ollama: https://ollama.com/download")
        if _omlx_fits():
            ui.say(INFO, "or, for large models on this Mac, oMLX: https://github.com/jundot/omlx")
        return
    if _omlx_fits() and ui.choose("Which should run your local models?", [
            "Ollama: the simplest, and the usual choice",
            "oMLX: built for Apple Silicon, for large models on this Mac"]) == 1:
        _install_omlx(ui, cfg)
        return
    if ui.confirm("Install Ollama, the simplest way to run models locally?", True,
                  "brew install ollama && brew services start ollama"):
        if ui.run(["brew", "install", "ollama"]) and ui.run(["brew", "services", "start", "ollama"]):
            if _wait_ollama(cfg):
                ui.say(OK, "Ollama is running")
            else:
                ui.say(WARN, "Ollama was installed but is not answering yet")


def _install_omlx(ui: UI, cfg: Config) -> None:
    """Homebrew, from oMLX's own tap, as its README describes."""
    steps = [["brew", "tap", "jundot/omlx", "https://github.com/jundot/omlx"],
             ["brew", "install", "jundot/omlx/omlx"],
             ["omlx", "start"]]          # also starts it at each login
    shown = " && ".join(" ".join(c) for c in steps)
    if not ui.confirm("Install oMLX and start it at each login?", True, shown):
        return
    if all(ui.run(c) for c in steps) and _wait_for(_omlx_url(), 90):
        ui.say(OK, f"oMLX is up; added {_add_server(cfg, 'omlx', _omlx_url())}")
    else:
        ui.say(WARN, "oMLX is not answering yet. Try `omlx diagnose`, then: llm-sidecar setup")


def _wait_ollama(cfg: Config, seconds: float = 20) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if _ollama_running(cfg):
            return True
        time.sleep(1.0)
    return False


def _roomy(r: dict) -> bool:
    """Fits, or is tight but still leaves a fifth of the machine free."""
    if r["verdict"] == "fits":
        return True
    usable, spare = r.get("usable_gib"), r.get("headroom_gib")
    return (r["verdict"] == "tight" and usable is not None and spare is not None
            and spare >= 0.2 * (usable + hardware.HEADROOM_GIB))


def _pick_suggestion(rows: list[dict]) -> dict | None:
    """The largest model that leaves a fifth of the machine's memory free.

    Not simply the largest marked "fits": that verdict wants 40% spare, which
    on 36 GB chose a dense 27B over the 35B with 3B active that runs five
    times as fast and was measured leaving 6 to 9 GiB free. A fifth is what
    separates "runs beside a browser" from "runs alone"."""
    best = [r for r in rows if _roomy(r)] or [r for r in rows if r["verdict"] == "tight"]
    return max(best, key=lambda r: (r["name"] not in SLOW, r["size_gib"])) if best else None


def step_models(ui: UI, cfg: Config, hw: dict) -> list[dict]:
    """A chat model that fits. Returns the installed rows."""
    ui.head("Local models: what you have")
    from . import catalogue
    # The advisor lists everything installed; an embedding model is not a
    # model to chat with, and has its own step below.
    rows = [r for r in hardware.advise(cfg) if not catalogue.is_specialised(r["id"])]
    for r in rows[:6]:
        mark = {"fits": OK, "tight": WARN, "too_big": BAD, "unknown": INFO}[r["verdict"]]
        size = f"{r['size_gib']:.1f} GiB" if r["size_gib"] else "size unknown"
        note = {"tight": " · tight on this machine", "too_big": " · too big for this machine",
                }.get(r["verdict"], "")
        if r["verdict"] == "too_big" and r.get("size_estimated"):
            # The server's guess before it has loaded the model, which can
            # be well over (local.py, _SIZES_FILE). Not a verdict yet.
            mark, note = INFO, " · may not fit (the server's estimate; measured once it has been loaded)"
        # A model that is too big is a fact about the model, not a failure
        # of the install: it does not count as a problem.
        ui.out(f"  {mark} {r['id']} · {size}{note}")
    if len(rows) > 6:
        ui.say(INFO, f"and {len(rows) - 6} more: llm-sidecar models")
    if any(r["verdict"] in ("fits", "tight", "unknown") for r in rows):
        return rows

    # Nothing usable installed. Suggest one for whichever runtime exists.
    if _ollama_running(cfg):
        pick = _pick_suggestion(hardware.suggest(hw))
        if pick:
            ui.say(WARN, f"no usable model installed. For this machine: {pick['name']} "
                         f"({pick['size_gib']:.0f} GiB) — {pick['why']}")
            if ui.confirm(f"Download it now ({pick['size_gib']:.0f} GiB)?", True,
                          f"ollama pull {pick['name']}"):
                ui.run(["ollama", "pull", pick["name"]])
                return hardware.advise(cfg)
        return rows
    servers = [s for s in local.status(cfg) if s["running"]]
    if servers and _apple_silicon():
        scored = [{"name": n, "size_gib": g, "why": w, **hardware.assess(int(g * hardware.GIB), hw)}
                  for n, g, w in MLX_SUGGESTIONS]
        pick = _pick_suggestion(scored)
        cmd = _hf_download(pick["name"]) if pick else None
        if pick:
            ui.say(WARN, f"no usable model on {servers[0]['name']}. For this machine: "
                         f"{pick['name']} ({pick['size_gib']:.0f} GiB) — {pick['why']}")
        if pick and cmd:
            if ui.confirm(f"Download it now ({pick['size_gib']:.0f} GiB)?", True, " ".join(cmd)):
                if ui.run(cmd):
                    ui.say(INFO, "downloaded to the Hugging Face cache. A server that was "
                                 "already running lists it after a restart (oMLX: omlx restart)")
                return hardware.advise(cfg)
        elif pick:
            ui.say(INFO, "download it from the server's own model page, then run this again")
        return rows
    ui.say(BAD, "no local model, and nothing running to download one with")
    return rows


def step_embeddings(ui: UI, cfg: Config) -> None:
    from . import embed

    ui.head("Embeddings (rank, similarity)")
    try:
        model, _ = embed.pick_model(cfg)
        ui.say(OK, f"{model}")
        return
    except SidecarError:
        pass
    if _ollama_running(cfg):
        name, gib = OLLAMA_EMBED
        ui.say(WARN, "no embedding model: embed and rank will refuse")
        if ui.confirm(f"Download {name} ({gib} GiB)?", True, f"ollama pull {name}"):
            ui.run(["ollama", "pull", name])
        return
    cmd = _hf_download(MLX_EMBED[0])
    if cmd and _apple_silicon() and any(s["running"] for s in local.status(cfg)):
        ui.say(WARN, "no embedding model: embed and rank will refuse")
        if ui.confirm(f"Download {MLX_EMBED[0]} ({MLX_EMBED[1]} GiB)?", True, " ".join(cmd)):
            ui.run(cmd)
        return
    ui.say(INFO, "no embedding model; embed and rank need one (they are local-only)")


def step_cloud(ui: UI, cfg: Config) -> dict:
    """Optional and off by default: both spend something."""
    from . import claude_cli

    ui.head("Cloud (optional)")
    changed = {"key": False}
    if cfg.has_cloud:
        ui.say(OK, f"OpenRouter key set (…{cfg.openrouter_api_key[-4:]}); budget is '{cfg.default_budget}'")
    else:
        ui.say(INFO, "no OpenRouter key: local models only. A key adds free cloud models "
                     "and nothing is billed while the budget stays 'free'")
        if ui.mode == "ask" and ui.confirm("Add an OpenRouter key now?", False):
            try:
                key = ui.secret("    Key (not shown, saved owner-only): ").strip()
            except EOFError:
                key = ""
            if key:
                cfg.openrouter_api_key = key
                changed["key"] = True
                ui.say(OK, "key accepted")
        else:
            ui.later.append("llm-sidecar config key sk-or-… --save")

    if cfg.claude_cli_enabled:
        ui.say(OK, "Claude subscription (claude/) is on")
    elif claude_cli.binary(cfg):
        ui.say(INFO, "Claude Code is installed. claude/ models would use your subscription's "
                     "allowance, and only when you name them")
        if ui.confirm("Turn claude/ on?", False, "llm-sidecar config claude-cli on"):
            cfg.claude_cli_enabled = True
    return changed


def step_search(ui: UI, cfg: Config) -> None:
    from . import searxng_native

    ui.head("Web search (answer, verify)")
    if searxng_native.installed():
        ui.say(OK, "SearXNG is installed")
        return
    ui.say(OK, "DuckDuckGo works with no setup")
    if platform.system() in ("Darwin", "Linux") and shutil.which("git"):
        ui.say(INFO, "SearXNG searches more engines and is rate-limited less; it runs at "
                     "login and takes a couple of minutes to install")
        if ui.confirm("Install SearXNG?", False, "llm-sidecar searxng install"):
            ui.run(SELF + ["searxng", "install"])


def _best_for_code(rows: list[dict]) -> str | None:
    """The installed model to code with: one that fits, preferring a model
    with few active parameters (fast enough to be an agent), then size."""
    from . import picker
    from .types import ModelInfo

    usable = [r for r in rows if r["verdict"] in ("fits", "tight")
              and r["size_gib"] >= 8]          # smaller than this cannot drive an agent
    usable = [r for r in usable if _roomy(r)] or usable
    if not usable:
        return None

    def key(r):
        m = ModelInfo(r["id"], r["name"], size_bytes=int(r["size_gib"] * hardware.GIB))
        is_moe = picker._work_per_token(m) < m.size_bytes
        return (is_moe, r["size_gib"])

    return max(usable, key=key)["id"]


def step_code(ui: UI, cfg: Config, rows: list[dict]) -> None:
    from . import code

    ui.head("Coding agent (llm-sidecar code)")
    if code.qwen_binary():
        ui.say(OK, "Qwen Code is installed")
    else:
        ui.say(INFO, "Qwen Code is not installed; `llm-sidecar code` needs it")
        if shutil.which("brew"):
            if ui.confirm("Install it?", False, "brew install qwen-code"):
                ui.run(["brew", "install", "qwen-code"])
        else:
            ui.later.append("install Qwen Code: https://github.com/QwenLM/qwen-code")

    ids = {r["id"] for r in rows}
    current = cfg.code_model if local.is_server_model(cfg.code_model) else f"ollama/{cfg.code_model}"
    if current in ids or f"{current}:latest" in ids:
        ui.say(OK, f"it will use {cfg.code_model}")
        return
    best = _best_for_code(rows)
    if not best:
        ui.say(INFO, f"it is set to {cfg.code_model}, which is not installed; no installed "
                     "model is large enough to code with (about 8 GiB and up)")
        return
    value = best if local.is_server_model(best) else best[len("ollama/"):]
    ui.say(INFO, f"it is set to {cfg.code_model}, which is not installed")
    if ui.confirm(f"Use {value} instead?", True, f"llm-sidecar code --model {value}"):
        cfg.code_model = value
        ui.say(OK, f"it will use {value}")


def step_service(ui: UI, cfg: Config) -> None:
    from . import service

    ui.head("Running in the background")
    try:
        s = service.status()
    except Exception:
        s = {"installed": False, "running": False}
    url = f"http://localhost:{cfg.daemon_port}"
    if s["installed"]:
        ui.say(OK if s["running"] else WARN,
               f"installed as a login service; {'running' if s['running'] else 'not running'} · {url}")
        return
    if platform.system() not in ("Darwin", "Linux"):
        ui.say(INFO, "no service integration on this platform; run `llm-sidecar serve`")
        return
    ui.say(INFO, f"not running at login. As a service every tool on this machine can use "
                 f"{url}/v1, and the dashboard is at {url}")
    if ui.confirm("Start it at login?", True, "llm-sidecar service install"):
        if not ui.run(SELF + ["service", "install"]):
            ui.say(WARN, "the service was not installed (see above); `llm-sidecar serve` "
                         "runs it in a terminal")


def step_try(ui: UI, cfg: Config) -> bool:
    """One real call. Everything above can look right and still not answer."""
    from . import client, picker
    from .types import NoWorkingModel

    ui.head("Trying it")
    try:
        t0 = time.time()
        pick = picker.pick(cfg, tier="fast")
        c = client.complete([{"role": "user", "content": "Reply with the word ready."}],
                            pick.model_id, cfg, max_tokens=200, temperature=0.0,
                            retry_on_throttle=False)
        where = "on this machine, free" if c.is_local else "cloud"
        ui.say(OK, f"{pick.model_name} answered in {time.time() - t0:.1f} s ({where})")
        return True
    except NoWorkingModel as e:
        ui.say(BAD, f"no model answered. {e}")
    except Exception as e:
        ui.say(BAD, f"the call failed: {type(e).__name__}: {str(e)[:160]}")
    return False


def step_next(ui: UI, cfg: Config, working: bool) -> None:
    url = f"http://localhost:{cfg.daemon_port}"
    ui.head("Using it")
    if working:
        ui.out('  llm-sidecar ask "why is the sky blue?"')
        ui.out('  llm-sidecar answer "what changed in Python 3.14?"     # from live sources, cited')
    ui.out(f"  export OPENAI_BASE_URL={url}/v1 OPENAI_API_KEY=unused   # any OpenAI-compatible tool")
    if shutil.which("claude"):
        ui.out("  claude mcp add llm-sidecar -- llm-sidecar mcp          # Claude Code")
    else:
        ui.out('  MCP clients: {"mcpServers": {"llm-sidecar": {"command": "llm-sidecar", "args": ["mcp"]}}}')
    if working:
        ui.out("  llm-sidecar bench                                       # how fast your models are here")
    ui.out("  llm-sidecar pull                                        # more models that fit this machine")
    ui.out("  llm-sidecar doctor                                      # check all of this again")
    if ui.later:
        ui.head("Not set up; run any of these when you want them" if ui.mode == "check"
                else "Skipped; run any of these later")
        for cmd in dict.fromkeys(ui.later):
            ui.out(f"  {cmd}")


def run(mode: str = "ask", ui: UI | None = None, cfg: Config | None = None) -> int:
    """The whole flow. Returns a process exit code: 0 when a model answers."""
    if mode == "ask" and ui is None and not (sys.stdin.isatty() and sys.stdout.isatty()):
        # No one to ask. Report instead of blocking on input().
        mode = "check"
    ui = ui or UI(mode)
    cfg = cfg or config_mod.load()
    before = (dict(cfg.local_servers), cfg.code_model, cfg.claude_cli_enabled)

    from . import __version__
    title = {"check": "check", "yes": "setup, taking the defaults", "ask": "setup"}[ui.mode]
    ui.out(f"llm-sidecar {__version__} — {title}")

    hw = step_machine(ui, cfg)
    step_runtime(ui, cfg)
    rows = step_models(ui, cfg, hw)
    step_embeddings(ui, cfg)
    cloud = step_cloud(ui, cfg)
    step_search(ui, cfg)
    # The trial call comes before the coding model is chosen: it loads a
    # model, and a server reports a loaded model's real size.
    working = step_try(ui, cfg)
    if working and any(r.get("size_estimated") for r in rows):
        rows = hardware.advise(cfg)
    step_code(ui, cfg, rows)

    # Saved before the service is started, so the service reads these
    # answers and not the file as it was.
    if ui.mode != "check" and (cloud["key"] or before != (
            dict(cfg.local_servers), cfg.code_model, cfg.claude_cli_enabled)):
        path = config_mod.save(cfg, include_api_key=cloud["key"])
        ui.say(INFO, f"settings saved to {path}")
        from . import cli
        cli._tell_daemon(cfg, "/config/local-servers", {"servers": cfg.local_servers})

    step_service(ui, cfg)
    step_next(ui, cfg, working)
    return 0 if working else 1
