"""`llm-sidecar code`: a coding agent on a local model, set up properly.

Qwen Code (the Qwen team's open-source terminal agent) talking to Ollama on
this machine, or to a local server from local.py (oMLX, mlx-lm, LM Studio…)
when the model is given as local/<server>/<model>. Nothing leaves the Mac:
no model provider, no subscription, no API credit. Qwen was chosen over
Claude Code for local use because its prompts are far smaller, and on a
laptop the time to read a prompt is most of the wait.

What this adds over running `qwen` by hand is the set-up that is easy to
get wrong and fails silently:

  context   Ollama serves a model at a fixed context (32K for qwen3.6) and
            drops whatever does not fit without saying so, which an agent
            experiences as forgetting the files it just read. A variant of
            the model with the context raised is created once, named
            sidecar-code-<model>-<N>k, and kept out of every other model
            list (it is the same weights).
  privacy   Qwen Code's own settings live in a folder the sidecar owns
            (QWEN_HOME), so ~/.qwen is never touched, and in them usage
            statistics, telemetry, update checks, the model-catalogue
            download and the feedback prompt are off.
  memory    The model is ~23 GB. If that is not free, other Ollama models
            are unloaded first, and it says so rather than letting the Mac
            swap.

A local server needs less of this: it serves the model at the context it
was built for, so there is no copy to make, and the rest applies unchanged.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import httpx

from . import config as config_mod
from . import local
from .config import Config
from .types import SidecarError

VARIANT_PREFIX = "sidecar-code-"
# The model's own page says it needs this Ollama. Older ones fail to load it
# with an unhelpful error.
MIN_OLLAMA = (0, 32, 4)
# Unified memory left for everything else while the model is loaded.
MEMORY_MARGIN_GIB = 4.0

WELL_KNOWN_QWEN = ("/opt/homebrew/bin/qwen", "/usr/local/bin/qwen",
                   "~/.local/bin/qwen", "~/.npm-global/bin/qwen")

# Environment that would send Qwen Code somewhere other than Ollama. Env
# vars outrank its settings file, so a stray OPENAI_BASE_URL in the shell
# would quietly route the user's code to a cloud provider.
SERVER_KEY_ENV = "LLM_SIDECAR_LOCAL_KEY"

REDIRECT_ENV = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL", "QWEN_MODEL",
                "DASHSCOPE_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL",
                "GEMINI_API_KEY", "GOOGLE_API_KEY")


class CodeError(SidecarError):
    """Something the user has to fix before the agent can start."""


def home() -> Path:
    # Read at call time, not import time, so a test or a second install
    # pointing the config elsewhere is honoured.
    return config_mod.CONFIG_DIR / "qwen-code"


def qwen_binary() -> str | None:
    found = shutil.which("qwen")
    if found:
        return found
    for p in WELL_KNOWN_QWEN:
        p = os.path.expanduser(p)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def variant_name(model: str, context: int) -> str:
    """sidecar-code-qwen3.6-35b-64k for qwen3.6:35b at 65536."""
    return f"{VARIANT_PREFIX}{model.replace(':', '-').replace('/', '-')}-{context // 1024}k"


def _version(raw: str) -> tuple[int, ...]:
    parts = []
    for p in raw.split("-")[0].split("."):
        digits = "".join(c for c in p if c.isdigit())
        parts.append(int(digits or 0))
    return tuple(parts)


def ollama_version(config: Config) -> str | None:
    try:
        return httpx.get(f"{config.ollama_host}/api/version", timeout=3).json().get("version")
    except (httpx.HTTPError, ValueError):
        return None


def _installed(config: Config) -> dict[str, dict]:
    r = httpx.get(f"{config.ollama_host}/api/tags", timeout=5)
    return {m["name"]: m for m in (r.json().get("models") or []) if m.get("name")}


def _has(installed: dict, name: str) -> bool:
    return name in installed or f"{name}:latest" in installed


def ensure_variant(config: Config, model: str, context: int) -> str:
    """The context-raised copy of `model`, created if missing. Costs no disk:
    Ollama shares the weights."""
    installed = _installed(config)
    if not _has(installed, model):
        raise CodeError(f"{model} is not installed. Download it with: ollama pull {model}")
    name = variant_name(model, context)
    if _has(installed, name):
        return name
    r = httpx.post(f"{config.ollama_host}/api/create", timeout=600, json={
        "model": name, "from": model, "parameters": {"num_ctx": context}, "stream": False})
    if r.status_code != 200:
        raise CodeError(f"Could not create {name}: {r.text[:300]}")
    return name


def sidecar_url(config: Config) -> str | None:
    """The sidecar's own address when it is running, or None. Through it a
    model on a local server can run on either Mac, or split across both."""
    url = f"http://127.0.0.1:{config.daemon_port}"
    try:
        r = httpx.get(f"{url}/health", timeout=2.0)
        return url if r.status_code == 200 and r.json().get("ok") else None
    except (httpx.HTTPError, ValueError, AttributeError):
        return None


def settings(config: Config, model_id: str, context: int,
             server: local.Server | None = None, sidecar: str | None = None) -> dict:
    """Qwen Code's settings.json: one local provider (Ollama, `server`, or
    the sidecar in front of it), nothing sent anywhere else."""
    generation = {
        # A local model reads a long agent prompt slowly; generous
        # timeouts so a first turn is not cut off mid-read.
        "timeout": 600_000,
        "streamIdleTimeoutMs": 600_000,
        "maxRetries": 1,
        "contextWindowSize": context,
    }
    if config.code_thinking is False:
        # Qwen Code's own switch, plus the request fields the servers read
        # (see local.NO_THINK): the agent's switch alone leaves a model that
        # thinks by default thinking.
        generation["reasoning"] = False
        generation["extra_body"] = dict(local.NO_THINK)
    if sidecar:
        # The sidecar refuses to send it anywhere the user has not called local.
        generation["extra_body"] = {**generation.get("extra_body", {}), "local_only": True}
        key_env, key, base, where = (SERVER_KEY_ENV, "local", f"{sidecar}/v1",
                                     "through llm-sidecar, local")
    elif server is None:
        key_env, key, base, where = ("OLLAMA_API_KEY", "ollama",
                                     f"{config.ollama_host.rstrip('/')}/v1", "Ollama, local")
    else:
        # A real key reaches the agent through its environment (child_env),
        # not this file: Qwen Code reads env first, and the file is not a
        # place for a secret.
        key_env, key, base, where = (SERVER_KEY_ENV, "local", f"{server.url}/v1",
                                     f"{server.name}, " + ("local" if server.on_this_machine
                                                           else "on your network"))
    return {
        "security": {"auth": {"selectedType": "openai"}},
        "model": {"name": model_id, "catalogRefresh": False},
        "env": {key_env: key},
        "modelProviders": {"openai": [{
            "id": model_id,
            "name": f"{model_id} ({where})",
            "envKey": key_env,
            "baseUrl": base,
            "generationConfig": generation,
        }]},
        "privacy": {"usageStatisticsEnabled": False},
        "telemetry": {"enabled": False},
        "general": {"enableAutoUpdate": False},
        "ui": {"enableUserFeedback": False},
    }


def write_settings(data: dict) -> Path:
    path = home() / "settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def child_env(base: dict | None = None, server_key: str | None = None) -> dict:
    env = dict(os.environ if base is None else base)
    for name in REDIRECT_ENV:
        env.pop(name, None)
    env[SERVER_KEY_ENV] = server_key or "local"
    env.update(
        QWEN_HOME=str(home()),
        OLLAMA_API_KEY="ollama",
        QWEN_TELEMETRY_ENABLED="false",
        QWEN_CODE_MODELS_DEV_REFRESH="off",
    )
    return env


def _model_size_gib(config: Config, model: str) -> float | None:
    m = _installed(config).get(model) or _installed(config).get(f"{model}:latest")
    return (m.get("size", 0) / 1024 ** 3) if m else None


def make_room(config: Config, model: str, variant: str) -> str | None:
    """A note for the user, or None when there is room. Unloads other Ollama
    models when that is what it takes."""
    from . import hardware

    need = _model_size_gib(config, model)
    free = hardware.available_now_gib()
    if need is None or free is None:
        return None
    try:
        loaded = {m["name"]: m.get("size", 0) / 1024 ** 3 for m in
                  httpx.get(f"{config.ollama_host}/api/ps", timeout=3).json().get("models") or []}
    except (httpx.HTTPError, ValueError):
        loaded = {}
    if variant in loaded or f"{variant}:latest" in loaded:
        return None
    if free >= need + MEMORY_MARGIN_GIB:
        return None
    others = [n for n in loaded if not n.startswith(VARIANT_PREFIX)]
    for name in others:
        try:
            httpx.post(f"{config.ollama_host}/api/generate", timeout=30,
                       json={"model": name, "keep_alive": 0})
        except httpx.HTTPError:
            pass
    free_after = hardware.available_now_gib() or free
    note = f"unloaded {', '.join(others)} to make room. " if others else ""
    if free_after >= need + MEMORY_MARGIN_GIB:
        return note.rstrip() or None
    return (f"{note}The model needs about {need:.0f} GiB and {free_after:.0f} GiB is free. "
            f"It may be slow, or make the Mac swap; closing an app first will help.")


def _served_hint(config: Config) -> str:
    """Models on local servers that could be used instead, as a sentence."""
    try:
        ids = [m.id for m in local.models(config)]
    except Exception:
        ids = []
    if not ids:
        return ""
    return (" Or use a model on a local server: llm-sidecar code --model "
            + ids[0] + (f" ({len(ids) - 1} more: llm-sidecar local)" if len(ids) > 1 else ""))


def prepare_server(config: Config, model: str, context: int, exe: str) -> dict:
    """The same, for local/<server>/<model>. No copy of the model is made:
    the server decides the context it serves, so the agent is told the
    smaller of what was asked for and what the model has."""
    try:
        srv, wire = local.resolve(model, config)
    except SidecarError as e:
        raise CodeError(str(e)) from e
    rows = local.listing(srv, timeout=5.0)
    # Only for a server on this Mac: to one elsewhere the request goes as named.
    sidecar = sidecar_url(config) if srv.on_this_machine else None
    if rows is None and not sidecar:
        raise CodeError(f"{srv.name} is not running at {srv.url}.")
    row = next((r for r in rows or [] if r["name"] == wire), None)
    if rows is not None and (row is None or row["kind"] != "chat"):
        have = ", ".join(r["name"] for r in rows if r["kind"] == "chat") or "none"
        raise CodeError(f"{srv.name} does not serve a chat model named {wire!r}. It has: {have}")
    if row and row["context_length"]:
        context = min(context, row["context_length"])
    if sidecar:
        # By its full name: the sidecar then picks the Mac, and never another model.
        path = write_settings(settings(config, model, context, sidecar=sidecar))
    else:
        path = write_settings(settings(config, wire, context, server=srv))
    return {"qwen": exe, "model": model, "variant": wire, "context": context,
            "settings": str(path), "ollama": None, "server": srv, "row": row, "sidecar": sidecar}


def make_room_server(config: Config, model: str, row: dict) -> str | None:
    """make_room for a model on a local server: a note, or None.

    The server manages its own models (oMLX evicts the least recently used
    when it needs to), so only what is outside its view is done here: other
    servers' models and Ollama's are asked to unload when memory is short."""
    from . import hardware

    if row.get("loaded") or not row.get("size_bytes") or not local.resolve(model, config)[0].on_this_machine:
        return None
    need = row["size_bytes"] / 1024 ** 3
    free = hardware.available_now_gib()
    if free is None or free >= need + MEMORY_MARGIN_GIB:
        return None
    dropped = []
    try:
        dropped += [m.split("/", 2)[2] for m in local.unload(config, keep=model)]
    except Exception:
        pass
    for name in sorted(hardware.loaded_models(config)):
        try:
            httpx.post(f"{config.ollama_host}/api/generate", timeout=30,
                       json={"model": name, "keep_alive": 0})
            dropped.append(name)
        except httpx.HTTPError:
            pass
    free_after = hardware.available_now_gib() or free
    note = f"unloaded {', '.join(dropped)} to make room. " if dropped else ""
    if free_after >= need + MEMORY_MARGIN_GIB:
        return note.rstrip() or None
    if row.get("size_estimated"):
        # The server's guess from the files, before it has loaded the model.
        # It was 34 GiB for a model that then ran in 21, so this is a
        # caution and not a prediction.
        return (f"{note}The server estimates about {need:.0f} GiB for this model, which it has "
                f"not loaded yet, and {free_after:.0f} GiB is free. It may still fit.")
    return (f"{note}The model needs about {need:.0f} GiB and {free_after:.0f} GiB is free. "
            f"It may be slow, or make the Mac swap; closing an app first will help.")


def alt_model(config: Config) -> str:
    """The second coding model, for `code --alt`: `code_alt_model`, or else
    the model `local` stands for."""
    if config.code_alt_model:
        return config.code_alt_model
    from . import choices
    try:
        model = choices.resolve(choices.LOCAL, config)
    except SidecarError as e:
        raise CodeError(f"no second coding model: {e} Set one with code_alt_model.") from e
    if model == choices._code(config):
        raise CodeError("the second coding model would be the first one again. "
                        "Set another with code_alt_model.")
    return model.removeprefix(local.OLLAMA_PREFIX)


def prepare(config: Config, model: str | None = None, context: int | None = None,
            alt: bool = False) -> dict:
    """Everything up to starting the agent. Returns what `run` needs."""
    model = model or (alt_model(config) if alt else config.code_model)
    context = int(context or (alt and config.code_alt_context) or config.code_context)
    exe = qwen_binary()
    if exe is None:
        raise CodeError("Qwen Code is not installed. Install it with: brew install qwen-code")
    if local.is_server_model(model):
        return prepare_server(config, model, context, exe)
    version = ollama_version(config)
    if version is None:
        raise CodeError(f"Ollama is not running at {config.ollama_host}. "
                        "Start it with: brew services start ollama." + _served_hint(config))
    if _version(version) < MIN_OLLAMA:
        raise CodeError(f"Ollama {version} is too old for {model}; it needs "
                        f"{'.'.join(map(str, MIN_OLLAMA))} or later. Update with: brew upgrade ollama")
    variant = ensure_variant(config, model, context)
    path = write_settings(settings(config, variant, context))
    return {"qwen": exe, "model": model, "variant": variant, "context": context,
            "settings": str(path), "ollama": version}


def _second(config: Config):
    """The second Mac a local-only request may use, or None."""
    from . import macs
    mac = macs.second(config)
    return mac if mac and mac.local and mac.use != "off" else None


def _where(config: Config, srv: local.Server, wire: str) -> str:
    mac = _second(config)
    if mac is None:
        return "this Mac, through llm-sidecar"
    from . import macs, split
    view = macs.look(srv, macs.HERE_TIMEOUT) if mac.split else None
    both = ", or split across both" if view and split.row_for(view, wire) else ""
    return f"this Mac or {mac.name}, whichever has room, through llm-sidecar{both}"


def run(config: Config, model: str | None = None, context: int | None = None,
        args: list[str] | None = None, check: bool = False, out=print, alt: bool = False) -> int:
    try:
        p = prepare(config, model, context, alt=alt)
    except (CodeError, httpx.HTTPError) as e:
        out(f"error: {e}")
        return 1
    srv = p.get("server")
    if srv is None:
        out(f"model   : {p['model']} at {p['context'] // 1024}K context (Ollama {p['ollama']}, local)")
    elif p.get("sidecar"):
        out(f"model   : {p['variant']} at {p['context'] // 1024}K context ({srv.name}, local)")
        out("runs on : " + _where(config, srv, p["variant"]))
    else:
        where = "local" if srv.on_this_machine else f"at {srv.url}: your code leaves this machine"
        out(f"model   : {p['variant']} at {p['context'] // 1024}K context ({srv.name}, {where})")
    out(f"agent   : Qwen Code, settings in {Path(p['settings']).parent}")
    out("privacy : statistics, telemetry, update checks and catalogue download off")
    if check:
        return 0
    if srv is None:
        note = make_room(config, p["model"], p["variant"])
    elif p.get("sidecar") and (_second(config) or not p["row"]):
        note = None     # the sidecar finds the room, on whichever Mac has it
    else:
        note = make_room_server(config, p["model"], p["row"])
    if note:
        out(f"memory  : {note}")
    out("The first reply takes a while: the model is loading and reading the agent's instructions.\n")
    sys.stdout.flush()
    os.execve(p["qwen"], [p["qwen"], *(args or [])],
              child_env(server_key=(config.daemon_token if p.get("sidecar") else srv.api_key)
                        if srv else None))
    return 0   # not reached
