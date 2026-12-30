"""Configuration — a plain dataclass, loaded from a JSON file plus env vars.

Deliberately has no database and no framework dependency: the whole point of
this package is that any tool can import it without inheriting someone else's
persistence layer. Callers that already have their own config (Agora, for
instance) can construct a Config directly and never touch the file at all.

Precedence, lowest to highest:
  built-in defaults  <  ~/.config/llm-sidecar/config.json  <  environment
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from dataclasses import MISSING, dataclass, field, asdict
from pathlib import Path

logger = logging.getLogger("llm_sidecar.config")
_saving = threading.Lock()

CONFIG_DIR = Path(os.getenv("LLM_SIDECAR_HOME", Path.home() / ".config" / "llm-sidecar"))
CACHE_DIR = Path(os.getenv("LLM_SIDECAR_CACHE", Path.home() / ".cache" / "llm-sidecar"))
CONFIG_FILE = CONFIG_DIR / "config.json"

# How long the OpenRouter model catalogue stays fresh before we refetch.
CATALOGUE_TTL_SECONDS = 24 * 60 * 60


@dataclass
class Config:
    # ── inference ─────────────────────────────────────────────────────────
    openrouter_api_key: str | None = None
    ollama_host: str = "http://localhost:11434"
    # Other local servers that speak the OpenAI API (oMLX, mlx-lm, mlx-vlm,
    # LM Studio, llama.cpp…), by name: {"omlx": "http://127.0.0.1:8000"}, or
    # {"omlx": {"url": …, "api_key": …, "thinking": true}}. Their models are
    # local/<name>/<model> and are treated like Ollama's. Declared, never
    # discovered: see local.py for why.
    local_servers: dict = field(default_factory=dict)

    # A second Mac running oMLX with the same model, used when this one is
    # full, busy or not running it (macs.py). Set with `llm-sidecar mac add`:
    # {"name": "mac2", "hosts": ["other.local"], "port": 8000, "api_key": …,
    #  "use": "auto" | "manual" | "off", "network": false, "split": true}.
    # `network` allows Wi-Fi and Ethernet; without it only a cable between the
    # two counts. `split`: use models set up with `mac split` when needed.
    second_mac: dict = field(default_factory=dict)
    # Hugging Face repos picked with `llm-sidecar mac choose`. Automatic
    # routing prefers these among local models; empty means any of them.
    chosen_models: list[str] = field(default_factory=list)

    # Explicit per-tier model pins. When a tier is unset, the picker resolves
    # it live against `default_budget` instead.
    models: dict[str, str] = field(default_factory=dict)  # {fast,balanced,powerful}
    default_budget: str = "free"  # free | cheap | best
    default_tier: str = "balanced"
    # Pin an embedding model. Unset means: prefer a purpose-built local one,
    # then a cloud one, then fall back to a chat model with a warning.
    embed_model: str | None = None

    # ── claude/ provider (Claude Code CLI) ────────────────────────────────
    # Off by default even where the CLI is installed, and that is a
    # deliberate asymmetry with Ollama. A local model costs nothing to call;
    # a subscription has an allowance the user cannot see from here, and
    # auto-routing would spend it on work they thought was free. So it has to
    # be switched on, and then named — see claude_cli.models().
    claude_cli_enabled: bool = False

    # When this Mac refuses a local model for want of memory, drop an idle
    # image model the sidecar is holding and ask once more.
    images_yield: bool = False
    # Explicit path, for a machine with more than one install.
    claude_cli_path: str | None = None
    # Strip ANTHROPIC_API_KEY and friends from the child process, so a call
    # the user believes their subscription covers is not silently billed to
    # an API key that happens to be in the environment.
    claude_cli_use_subscription: bool = True
    # Generous: a process spawn plus a cold model on a long prompt. The whole
    # call is one subprocess, so there is no partial result to salvage.
    claude_cli_timeout: float = 300.0

    # ── claude-api/ provider (Anthropic API, paid from API credits) ──────
    # Off by default for the same reason as claude/: it spends something the
    # user may not be watching. See claude_api.py.
    claude_api_enabled: bool = False
    # What your plan grants each billing period, in USD. The sidecar stops
    # sending at 95% of it by its own count, so nothing is billed past the
    # free credit. 0 refuses every call.
    claude_api_monthly_credit_usd: float = 100.0
    # Day of the month the grant renews (your plan's billing date).
    claude_api_reset_day: int = 1
    # low | medium | high | xhigh | max. Low suits summarising and
    # classifying, which is what most sidecar calls are.
    claude_api_effort: str = "low"

    # ── code (llm-sidecar code: Qwen Code on a local model) ───────────────
    code_model: str = "qwen3.6:35b"
    # `llm-sidecar code --alt`: a second coding model. "" is the model `local` stands for.
    code_alt_model: str = ""
    # What `local-alt` means. Unset picks an installed model different from
    # `local`; see choices.py.
    local_alt_model: str = ""
    # Or a model on a local server: local/omlx/<model>. See code.py.
    # 64K is what coding agents need to hold a few files and the agent's own
    # instructions; Ollama's default for this model is 32K.
    code_context: int = 65536
    # The same for `--alt`, whose model may have less room. 0 is `code_context`.
    code_alt_context: int = 0
    # None leaves thinking to the agent and the model's own default. False
    # asks the model to answer without it: faster, and on short tasks no
    # less accurate. True is the same as None today.
    code_thinking: bool | None = None

    # ── local model thinking ──────────────────────────────────────────────
    # Off for the sidecar's own calls to Ollama (summarise, classify,
    # answer…). A thinking model otherwise spends its token budget reasoning
    # and can return no answer at all; qwen3.6 with 300 tokens did exactly
    # that. Agents that want thinking (llm-sidecar code) talk to Ollama
    # directly and are unaffected.
    ollama_thinking: bool = False

    # ── search ────────────────────────────────────────────────────────────
    # "auto" probes for a local SearXNG and falls back to DuckDuckGo, so a
    # fresh install works with no setup but transparently upgrades if the
    # user runs an instance.
    search_provider: str = "auto"  # auto | ddg | searxng
    searxng_url: str = "http://localhost:8888"

    # ── cache ─────────────────────────────────────────────────────────────
    # Only deterministic (temperature 0) completions are cached — see cache.py.
    cache_enabled: bool = True
    cache_ttl_seconds: float = 7 * 24 * 60 * 60
    # Searches expire faster: the point of a live search is that it's live.
    search_cache_ttl_seconds: float = 60 * 60
    # Fetched pages sit between the two: more stable than a search ranking,
    # less stable than a model's answer to a fixed prompt.
    page_cache_ttl_seconds: float = 6 * 60 * 60
    # Size budget for the whole cache directory, trimmed oldest-first.
    cache_max_bytes: int = 256 * 1024 * 1024

    # ── ledger ────────────────────────────────────────────────────────────
    ledger_enabled: bool = True

    # ── concurrency ───────────────────────────────────────────────────────
    # Parallel searches when gathering evidence for many claims at once.
    # Higher finishes sooner but is likelier to trip a provider's rate limit;
    # DuckDuckGo in particular does not enjoy this.
    max_search_workers: int = 4
    # Verification batches run concurrently against one model; keep this modest.
    max_verify_workers: int = 3
    # Re-check unverified claims against full page text rather than snippets.
    # Costs a page fetch and one extra model call per unresolved claim.
    verify_escalate: bool = True
    # Concurrency ceiling for Sidecar.complete_many().
    max_completion_workers: int = 5

    # ── resolution ────────────────────────────────────────────────────────
    # How long a tier keeps its resolved model before being re-verified. The
    # pretest proved the model worked *then*; free tiers do not stay working.
    resolution_ttl_seconds: float = 15 * 60

    # ── daemon ────────────────────────────────────────────────────────────
    # Loopback by default and deliberately so: this process holds an API key
    # and will spend real money on request. Binding it to 0.0.0.0 hands that
    # to anything on the network.
    daemon_host: str = "127.0.0.1"
    daemon_port: int = 4001
    # When set, requests must present it as `Authorization: Bearer <token>`.
    # Off by default — on a loopback socket the OS is already the boundary —
    # but worth setting on a shared machine.
    daemon_token: str | None = None
    # Browser origins allowed to call the daemon.
    #
    # Empty by default, and that is a security decision rather than laziness:
    # the daemon is unauthenticated on loopback, so a permissive
    # Access-Control-Allow-Origin would let any page you happen to visit spend
    # your OpenRouter credit and read anything the daemon can reach. Name the
    # origins you actually want — a Chrome extension is
    # "chrome-extension://<id>" — or set "*" if you have decided that is fine.
    cors_origins: list[str] = field(default_factory=list)
    # The dashboard is served by the daemon. Turn it off for a headless
    # deployment, or if you'd rather not have an unauthenticated page on the
    # port at all.
    ui_enabled: bool = True
    # Extra Host names the daemon answers to, beyond loopback, *.ts.net and
    # the Docker host aliases. See phone.allowed_host() for why there is a
    # list at all: a loopback port is reachable from any web page through
    # DNS rebinding unless the Host header is checked.
    allowed_hosts: list[str] = field(default_factory=list)

    # ── network ───────────────────────────────────────────────────────────
    request_timeout: float = 300.0
    pretest_timeout: float = 15.0
    # Backoff schedule for 429/503. Length also caps the retry count.
    retry_delays: tuple[float, ...] = (5.0, 20.0)

    # ── identification (OpenRouter attributes calls to these) ─────────────
    referer: str = "https://github.com/awaistechnologist/llm-sidecar"
    app_title: str = "llm-sidecar"

    @property
    def has_cloud(self) -> bool:
        return bool(self.openrouter_api_key)

    def tier_model(self, tier: str) -> str | None:
        """The pinned model for a tier, or None if it should be auto-picked."""
        return self.models.get(tier) or None


def _restrict(path: Path) -> None:
    """Make a file holding a key owner-only. Files saved before 0.12 were
    created world-readable; this tightens them the next time they are read."""
    try:
        if path.stat().st_mode & 0o077:
            os.chmod(path, 0o600)
    except OSError:
        pass


def mask_key(key: str | None) -> str:
    """How a key is shown: its last characters, or only that there is one
    when those would be much of it."""
    return "" if not key else f"…{key[-4:]}" if len(key) >= 12 else "set"


def _well_formed(data: dict, path: Path) -> dict:
    """The settings whose value is the kind of thing it should be. One typed
    wrong is ignored with a warning that names it, rather than failing later
    somewhere that says nothing about the file."""
    out = dict(data)
    for name, f in Config.__dataclass_fields__.items():
        if name not in out:
            continue
        default = f.default_factory() if f.default is MISSING else f.default
        kind = (str if "str" in f.type else bool) if default is None else type(default)
        value = out[name]
        fits = (value is None if default is None else False) or (
            isinstance(value, bool) if kind is bool
            else isinstance(value, (int, float)) and not isinstance(value, bool) if kind in (int, float)
            else isinstance(value, (list, tuple)) if kind in (list, tuple)
            else isinstance(value, kind))
        if fits and name == "models":
            out[name] = {k: v for k, v in value.items() if isinstance(v, str)}
        if fits and name == "retry_delays":
            fits = all(isinstance(v, (int, float)) for v in value)
        if not fits:
            logger.warning("%s: %r has the wrong kind of value, so it is ignored", path, name)
            out.pop(name)
    return out


def _from_file(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            logger.warning("%s is not a JSON object, so it is ignored", path)
            return {}
        data = _well_formed(data, path)
        second = data.get("second_mac")
        if (data.get("openrouter_api_key") or (
                isinstance(second, dict) and second.get("api_key")) or any(
                isinstance(v, dict) and v.get("api_key")
                for v in (data.get("local_servers") or {}).values())):
            _restrict(path)
        return data
    except (json.JSONDecodeError, OSError):
        # A broken config file should not stop the process from starting —
        # env vars and defaults are enough to run.
        return {}


def _flag(name: str) -> bool | None:
    """A tri-state env boolean: True, False, or unset.

    The older LLM_SIDECAR_NO_* vars are presence-only, which cannot express
    "off" for a setting whose default is off — `LLM_SIDECAR_CLAUDE_CLI=0`
    has to mean no, not yes."""
    raw = os.getenv(name)
    if raw is None:
        return None
    return raw.strip().lower() not in ("", "0", "false", "no", "off")


def _from_env() -> dict:
    out: dict = {}
    # OPENROUTER_API_KEY (rather than an LLM_SIDECAR_ prefix) so an existing
    # environment that already talks to OpenRouter works unchanged.
    key = os.getenv("OPENROUTER_API_KEY")
    if key:
        out["openrouter_api_key"] = key
    if os.getenv("OLLAMA_HOST"):
        out["ollama_host"] = os.environ["OLLAMA_HOST"]
    if os.getenv("LLM_SIDECAR_LOCAL_SERVERS"):
        # name=url pairs: omlx=http://127.0.0.1:8000,mlx=http://127.0.0.1:8080
        pairs = {}
        for part in os.environ["LLM_SIDECAR_LOCAL_SERVERS"].split(","):
            name, sep, url = part.strip().partition("=")
            if sep and name.strip() and url.strip():
                pairs[name.strip()] = url.strip()
        if pairs:
            out["local_servers"] = pairs
    if os.getenv("LLM_SIDECAR_BUDGET"):
        out["default_budget"] = os.environ["LLM_SIDECAR_BUDGET"]
    if os.getenv("LLM_SIDECAR_SEARCH_PROVIDER"):
        out["search_provider"] = os.environ["LLM_SIDECAR_SEARCH_PROVIDER"]
    if os.getenv("SEARXNG_URL"):
        out["searxng_url"] = os.environ["SEARXNG_URL"]
    if os.getenv("LLM_SIDECAR_HOST"):
        out["daemon_host"] = os.environ["LLM_SIDECAR_HOST"]
    if os.getenv("LLM_SIDECAR_PORT"):
        try:
            out["daemon_port"] = int(os.environ["LLM_SIDECAR_PORT"])
        except ValueError:
            pass
    if os.getenv("LLM_SIDECAR_TOKEN"):
        out["daemon_token"] = os.environ["LLM_SIDECAR_TOKEN"]
    if os.getenv("LLM_SIDECAR_CORS_ORIGINS"):
        out["cors_origins"] = [o.strip() for o in
                               os.environ["LLM_SIDECAR_CORS_ORIGINS"].split(",") if o.strip()]
    if os.getenv("LLM_SIDECAR_HOSTS"):
        out["allowed_hosts"] = [h.strip().lower() for h in
                                os.environ["LLM_SIDECAR_HOSTS"].split(",") if h.strip()]
    if os.getenv("LLM_SIDECAR_EMBED_MODEL"):
        out["embed_model"] = os.environ["LLM_SIDECAR_EMBED_MODEL"]
    if _flag("LLM_SIDECAR_CLAUDE_CLI") is not None:
        out["claude_cli_enabled"] = _flag("LLM_SIDECAR_CLAUDE_CLI")
    if _flag("LLM_SIDECAR_CLAUDE_API") is not None:
        out["claude_api_enabled"] = _flag("LLM_SIDECAR_CLAUDE_API")
    if os.getenv("LLM_SIDECAR_CLAUDE_API_CREDIT"):
        try:
            out["claude_api_monthly_credit_usd"] = float(os.environ["LLM_SIDECAR_CLAUDE_API_CREDIT"])
        except ValueError:
            pass
    if os.getenv("LLM_SIDECAR_CODE_MODEL"):
        out["code_model"] = os.environ["LLM_SIDECAR_CODE_MODEL"]
    if os.getenv("LLM_SIDECAR_CLAUDE_CLI_PATH"):
        out["claude_cli_path"] = os.environ["LLM_SIDECAR_CLAUDE_CLI_PATH"]
    if os.getenv("LLM_SIDECAR_NO_UI"):
        out["ui_enabled"] = False
    if os.getenv("LLM_SIDECAR_NO_CACHE"):
        out["cache_enabled"] = False
    if os.getenv("LLM_SIDECAR_NO_LEDGER"):
        out["ledger_enabled"] = False

    # Per-tier pins: LLM_SIDECAR_MODEL_FAST etc.
    models = {}
    for tier in ("fast", "balanced", "powerful"):
        v = os.getenv(f"LLM_SIDECAR_MODEL_{tier.upper()}")
        if v:
            models[tier] = v
    if models:
        out["models"] = models
    return out


def key_source(config: Config) -> str | None:
    """Where the OpenRouter key in use came from: "env", "file" (saved on
    this machine), "session" (set on the running daemon only), or None."""
    key = config.openrouter_api_key
    if not key:
        return None
    if os.getenv("OPENROUTER_API_KEY") == key:
        return "env"
    if _from_file(CONFIG_FILE).get("openrouter_api_key") == key:
        return "file"
    return "session"


def load(**overrides) -> Config:
    """Build a Config from file + env, with keyword overrides winning outright."""
    data: dict = {}
    data.update(_from_file(CONFIG_FILE))
    # Merge rather than replace the models dict, so an env pin for one tier
    # doesn't wipe file pins for the others.
    pins = data.get("models") or {}
    data.update(_from_env())
    if pins:
        data["models"] = {**pins, **data["models"]}
    data.update({k: v for k, v in overrides.items() if v is not None})

    known = {f.name for f in Config.__dataclass_fields__.values()}
    clean = {k: v for k, v in data.items() if k in known}
    if "retry_delays" in clean:
        clean["retry_delays"] = tuple(clean["retry_delays"])
    return Config(**clean)


def _put(data: dict) -> None:
    # Owner-only from the first byte (mkstemp): the file can hold an API key.
    fd, tmp = tempfile.mkstemp(dir=CONFIG_DIR, prefix="config.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, CONFIG_FILE)
    except BaseException:
        os.unlink(tmp)
        raise


def pin(tier: str, model: str) -> dict:
    """Save one tier's model, or none for "", without touching the others.
    Returns the pins now in the file."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with _saving:
        data = _from_file(CONFIG_FILE)
        pins = dict(data.get("models") or {})
        pins.pop(tier, None)
        if model:
            pins[tier] = model
        _put({**data, "models": pins})
        return pins


def save(config: Config, include_api_key: bool = False,
         clear_api_key: bool = False, only: tuple[str, ...] | None = None) -> Path:
    """Persist config to disk. Returns the path written.

    The API key is not *written* unless explicitly requested — this file is
    plain JSON in the user's home directory, and a key belongs in the
    environment or a keyring rather than sitting on disk in the clear.

    "Don't write the key" is not the same as "delete the key", and conflating
    them was a real bug: saving any unrelated setting — a budget change, a
    provider toggle — rewrote the file without the key and silently
    deauthenticated a user who had deliberately persisted one. So a key
    already on disk is carried over untouched unless the caller is explicitly
    setting or clearing it.

    `only` names the settings that changed: every other one is left as the
    file has it. The daemon needs this. Its copy of the config dates from when
    it started, and writing all of it back undid whatever had been edited or
    saved since."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    data = asdict(config)
    data["retry_delays"] = list(config.retry_delays)
    if not include_api_key:
        data.pop("openrouter_api_key", None)
    # One at a time: each save reads the file, changes it and puts it back.
    with _saving:
        on_disk = _from_file(CONFIG_FILE)
        if not include_api_key and not clear_api_key and on_disk.get("openrouter_api_key"):
            # As it is now: another save may have cleared it a moment ago.
            data["openrouter_api_key"] = on_disk["openrouter_api_key"]
        if only is not None:
            data = {**on_disk, **{k: data[k] for k in only if k in data}}
            if clear_api_key:
                data.pop("openrouter_api_key", None)
        else:
            # What the environment says is for this run, not for the file.
            for k, v in _from_env().items():
                if k == "models":
                    pins = {t: m for t, m in data[k].items() if v.get(t) != m}
                    data[k] = {**{t: m for t, m in (on_disk.get(k) or {}).items() if t in v}, **pins}
                elif k in data and data[k] == v and k != "openrouter_api_key":
                    data.pop(k)
                    if k in on_disk:
                        data[k] = on_disk[k]
        _put(data)
    return CONFIG_FILE
