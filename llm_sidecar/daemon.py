"""HTTP daemon — the sidecar proper.

Speaks the chat-completions wire format that every provider copied from
OpenAI, which means any tool that lets you override its base URL can route
through this and inherit the verified picking, free-tier rotation and backoff
without a line of integration code:

    llm-sidecar serve
    export OPENAI_BASE_URL=http://localhost:4001/v1

The daemon does not care that the format is named after OpenAI, and neither
does anything it talks to — Ollama and OpenRouter both accept the same shape.

Run:
    python -m llm_sidecar.daemon
    uvicorn llm_sidecar.daemon:app --port 4001
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid

from pathlib import Path
from urllib.parse import unquote_plus

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from starlette.concurrency import run_in_threadpool

from . import Sidecar, __version__, caller, choices, claude_api, claude_cli, client, local, macs, private
from .config import Config
from .types import NoWorkingModel, SidecarError, shorten

logger = logging.getLogger("llm_sidecar.daemon")

# Model names that mean "you decide" rather than naming a specific model.
TIER_ALIASES = ("fast", "balanced", "powerful")
BUDGET_ALIASES = ("free", "cheap", "best")


class Message(BaseModel):
    role: str
    content: str = ""


class LocalServersRequest(BaseModel):
    servers: dict = {}


class SecondMacRequest(BaseModel):
    second_mac: dict = {}


class ChosenModelsRequest(BaseModel):
    models: list[str] = []


class TierRequest(BaseModel):
    tier: str
    # Empty string clears the pin and returns the tier to auto-resolution.
    model: str = ""


class Routed(BaseModel):
    """A request that lets the app say where the work runs, with the same
    words as chat's `model`: local, free, an exact id and so on."""
    model: str = ""
    local_only: bool = False


class SummariseRequest(Routed):
    text: str
    style: str = "brief"
    focus: str = ""


class ApiKeyRequest(BaseModel):
    # Empty string clears the key and returns the sidecar to local-only.
    key: str = ""
    # Write it to ~/.config/llm-sidecar/config.json in plaintext. Off by
    # default: the caller has to ask for that explicitly.
    persist: bool = False


class ImagesYieldRequest(BaseModel):
    enabled: bool


class ClaudeCliRequest(BaseModel):
    enabled: bool = False
    # None leaves the configured path alone; "" clears it back to PATH lookup.
    path: str | None = None


class BudgetRequest(BaseModel):
    budget: str


class ClaudeApiRequest(BaseModel):
    enabled: bool | None = None
    monthly_credit_usd: float | None = Field(default=None, allow_inf_nan=False)
    reset_day: int | None = None


class EmbedRequest(BaseModel):
    # Named `input` to match the OpenAI embeddings shape, so existing clients
    # work unchanged. Accepts a string or a list, as that API does.
    input: str | list[str]
    model: str = ""
    # "query" | "document" | "symmetric" — selects the task prefix the model
    # was trained with. Retrieval means embedding these differently.
    task: str = "symmetric"
    local_only: bool = False


class RankRequest(BaseModel):
    query: str
    candidates: list[str]
    model: str = ""
    top_k: int | None = None
    local_only: bool = False


class AskRequest(Routed):
    question: str
    # Override the search query when the question itself searches badly.
    query: str = ""
    max_sources: int = 4
    read_pages: int = 3
    # "local" searches and reads pages ourselves (free). "openrouter" has
    # OpenRouter retrieve and answer in one call — better sources, but billed.
    via: str = "local"


class ClassifyRequest(Routed):
    items: list[str]
    labels: list[str]
    multi: bool = False


class ExtractRequest(Routed):
    text: str
    fields: dict[str, str]


class TextRequest(Routed):
    text: str


class SearchRequest(BaseModel):
    query: str
    max_results: int = 5
    news: bool = False
    exclude_domains: list[str] = []
    # Always refused: a search leaves this machine. Taken so that it is not
    # ignored, which would be the opposite of what was asked.
    local_only: bool = False


class ReadRequest(BaseModel):
    url: str
    local_only: bool = False
    max_chars: int = 20000


class VerifyRequest(Routed):
    claims: list[str]


class ImageRequestBody(BaseModel):
    prompt: str = ""
    profile: str = "standard"
    negative: str | None = None
    refs: list[str] = []
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    seed: int | None = None
    out_dir: str = "."
    stem: str = "image"
    # Exact file name, when the caller has its own scheme. Default is
    # <stem>_<seed>.png.
    filename: str | None = None
    project: str = ""
    # Defaults to True so a caller who never thought about licensing is
    # refused a non-commercial profile rather than quietly handed one.
    commercial: bool = True
    skip_existing: bool = True
    resolution: int | None = None
    # Wait this long for free memory before a 503. See ImageRequest.
    wait_for_memory_s: float = 300


class ImagePrepareBody(BaseModel):
    profile: str
    wait_for_memory_s: float = 300
    measure: bool = True


# With no limit given, a reply is capped at 1000 tokens: enough for a chat
# answer, and a bound on what a forgotten field can spend. An agent's turn
# may be a whole file written through a tool call, which that would cut off
# mid-argument and leave unparseable.
DEFAULT_MAX_TOKENS = 1000
DEFAULT_MAX_TOKENS_TOOLS = 8192


class ChatRequest(BaseModel):
    # Fields this model does not name are kept, and the ones a provider
    # should see (tools, tool_choice, stop, seed…) are passed on: see
    # client.REQUEST_FIELDS.
    model_config = ConfigDict(extra="allow")

    # Required by the format, but often meaningless here — see resolve_target.
    model: str = "auto"
    # Non-standard, additive. `model` can only express one axis at a time, so
    # there was no way to ask for "powerful" and "best" together; a separate
    # field is clearer than inventing a compound alias.
    budget: str = ""
    # fast | balanced | powerful, beside a budget.
    tier: str = ""
    # Allow another model if the one asked for cannot answer: local-alt for
    # local, local for local-code and free. Never for an exact model name.
    fallback: bool = False
    # Refuse anything that would leave this machine (private.py).
    local_only: bool = False
    # Passed straight through to the provider, which enforces it at decode
    # time. Both Ollama's shim and OpenRouter accept a full json_schema.
    response_format: dict | None = None
    # Whole messages, as sent. An agent's carry tool calls and tool results,
    # and a vision request's content is a list of parts; reducing each to
    # role and text, as this used to, dropped all of it.
    messages: list[dict]
    stream: bool = False
    temperature: float = 0.7
    max_tokens: int | None = Field(default=None, ge=1)
    # The newer name for the same thing; current OpenAI clients send it.
    max_completion_tokens: int | None = Field(default=None, ge=1)

    def limit(self) -> int:
        given = self.max_tokens or self.max_completion_tokens
        if given:
            return given
        return DEFAULT_MAX_TOKENS_TOOLS if self.extras().get("tools") else DEFAULT_MAX_TOKENS

    def extras(self) -> dict:
        return client.request_extras(self.model_extra)


# Why a call failed, for a program to read: sent as this header, and in a
# streamed reply as `error.code`. Image routes send their exception's name.
ERROR_HEADER = "X-Sidecar-Error"
BUSY_RETRY_S = 30


def server_said(e: Exception) -> str:
    """The reason in a model server's refusal, which the exception leaves out:
    "400 Bad Request" says nothing, the body says there is no room."""
    response = getattr(e, "response", None)
    if response is None:
        return ""
    try:
        body = response.json()
        error = body.get("error")
        said = error.get("message") if isinstance(error, dict) else error
        return shorten(str(said or body.get("detail") or ""), 500)
    except Exception:       # not JSON, or a stream body never read
        return ""


def error_code(e: Exception) -> str | None:
    """busy | no_room | usage_limit | login | local_only, or None for anything else.

    `busy` is worth asking again soon. `no_room` is not: the model, or this
    prompt beside it, does not fit in the memory there is, and that changes
    when something is closed, not in half a minute."""
    if isinstance(e, claude_cli.ClaudeCliLimitError | claude_api.ClaudeApiBudgetError):
        return "usage_limit"
    if isinstance(e, claude_cli.ClaudeCliAuthError | claude_api.ClaudeApiAuthError):
        return "login"
    if isinstance(e, private.LocalOnlyError):
        # A server too busy to say where it runs is worth asking again.
        return "busy" if "did not answer" in str(e) else "local_only"
    status = getattr(e, "status", None) or getattr(
        getattr(e, "response", None), "status_code", None)
    # 507 is a local server with no room for the model. oMLX refuses a prompt
    # that would not fit with a 400, and only the body says so.
    said = server_said(e).lower()
    if status == 507 or "memory guard" in said or "does not fit" in said:
        return "no_room"
    if isinstance(e, NoWorkingModel) or status in (429, 503):
        return "busy"
    return None


def failure(e: Exception) -> HTTPException:
    """The response for a failed call. `busy` is worth retrying; the rest
    are not."""
    code = error_code(e)
    headers = {ERROR_HEADER: code} if code else {}
    if code == "busy":
        status = 503
        headers["Retry-After"] = str(BUSY_RETRY_S)
    elif code == "no_room":
        status = 507
    else:
        status = getattr(e, "http_status", 400) if isinstance(e, SidecarError) else 502
    detail = (str(e) if isinstance(e, SidecarError | NoWorkingModel)
              else f"Upstream call failed: {server_said(e) or e}")
    if code == "no_room":
        detail += (" To get an answer anyway: send fallback true with the model local, "
                   "or ask for a smaller model such as local-alt.")
    return HTTPException(status_code=status, detail=detail, headers=headers or None)


def create_app(config: Config | None = None) -> FastAPI:
    from . import config as config_mod

    cfg = config or config_mod.load()
    sidecar = Sidecar(cfg)
    app = FastAPI(title="llm-sidecar", version=__version__)

    if cfg.cors_origins:
        # Opt-in only. The daemon is unauthenticated on loopback, so a
        # permissive Access-Control-Allow-Origin would let any page you happen
        # to visit spend your OpenRouter credit and read whatever the daemon
        # can reach. Naming the origins keeps that decision explicit.
        from fastapi.middleware.cors import CORSMiddleware

        wildcard = "*" in cfg.cors_origins
        if wildcard:
            logger.warning(
                "CORS is open to every origin. Any website you visit can now "
                "call this daemon. Set LLM_SIDECAR_TOKEN, or name specific "
                "origins instead."
            )
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.cors_origins,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
            # Meaningless with a wildcard origin, and we do not use cookies.
            allow_credentials=False,
        )

    # Compress pages and JSON. The phone reaches this over Tailscale, where a
    # round trip on phone Wi-Fi is ~100 ms, and the app page alone is ~96 KB.
    # Starlette leaves text/event-stream alone, so streaming is unaffected.
    from starlette.middleware.gzip import GZipMiddleware
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    # Before anything else answers: see phone.py for why a loopback daemon
    # checks the Host header (DNS rebinding, and Tailscale making phone
    # requests arrive from 127.0.0.1).
    from . import phone as phone_mod

    # Registered before the host guard, so it runs inside it: a refused
    # request is not worth looking up.
    @app.middleware("http")
    async def note_caller(request, call_next):
        if request.headers.get(private.HEADER, "").strip().lower() in ("1", "true", "yes"):
            private.require()
        if request.method == "POST":
            peer = request.client
            caller.current.set(await run_in_threadpool(
                caller.describe, request.headers,
                peer.host if peer else None, peer.port if peer else None))
        return await call_next(request)

    phone_mod.install_host_guard(app, cfg)

    def require_token(authorization: str | None = Header(default=None)) -> None:
        """Optional shared-secret gate.

        Note the deliberate asymmetry: when no token is configured we accept
        anything, including the dummy keys tools send because the format
        demands an api_key field. The loopback bind is the real boundary."""
        if not cfg.daemon_token:
            return
        expected = f"Bearer {cfg.daemon_token}"
        if authorization != expected:
            raise HTTPException(status_code=401, detail="Invalid or missing bearer token.")

    def resolve_target(name: str) -> dict:
        """Turn the request's `model` field into routing instructions.

        Three cases, in order:
          - a tier or budget alias  -> route by that
          - something that looks like a real model id (has a `/`, as both
            OpenRouter and our ollama/ ids do) -> use it verbatim
          - anything else ("gpt-4o", "auto", whatever the tool hardcoded)
            -> ignore it and route by the configured default

        That last case is the point of the daemon: a tool that only knows how
        to ask for "gpt-4o" gets a working free model instead, and never finds
        out."""
        n = (name or "").strip()
        if n in choices.ALIASES:
            return {"model": n}
        if n in TIER_ALIASES:
            return {"tier": n}
        if n in BUDGET_ALIASES:
            return {"budget": n}
        if "/" in n:
            return {"model": n}
        return {}

    @app.get("/health")
    def health() -> dict:
        return {"ok": True, "version": __version__, "has_cloud": cfg.has_cloud,
                "budget": cfg.default_budget, "resolved": sidecar.resolved}

    @app.get("/", include_in_schema=False)
    def dashboard():
        if not cfg.ui_enabled:
            raise HTTPException(
                status_code=404,
                detail="The dashboard is disabled. Start without --no-ui (or unset "
                       "LLM_SIDECAR_NO_UI) to enable it. The API is unaffected.",
            )
        return _page()

    def _page():
        """The single-page dashboard.

        Served from the package rather than a separate static host: this is a
        loopback process the user already runs, and a UI that needs its own
        deployment step is a UI nobody opens."""
        page = Path(__file__).parent / "ui" / "index.html"
        if not page.exists():
            return HTMLResponse("<h1>llm-sidecar</h1><p>Dashboard asset missing.</p>",
                                status_code=500)
        # Explicit encoding: the default is locale-dependent, and on
        # Windows that is cp1252, which mangles every em-dash and box
        # character in the page. CI on windows-latest caught this.
        return HTMLResponse(page.read_text(encoding="utf-8"))

    def _op(fn, *args, **kwargs):
        """Run a capability and translate its failures into HTTP.

        Every tool panel in the dashboard funnels through here so the error
        contract is identical no matter which capability misbehaves."""
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if not isinstance(e, SidecarError | NoWorkingModel):
                logger.exception("operation failed")
            raise failure(e) from e

    # The phone app: /app/, its manifest and worker, and the image gallery.
    phone_mod.install_routes(app, cfg, sidecar, require_token, _op)

    @app.post("/v1/embeddings")
    def embeddings(req: EmbedRequest, _: None = Depends(require_token)) -> dict:
        """Embeddings, in the OpenAI response shape so existing clients work.

        On this machine, unless `model` is the full id of a cloud one."""
        texts = [req.input] if isinstance(req.input, str) else req.input
        if req.local_only or req.model in choices.ALIASES:
            private.require()
        result = _op(sidecar.embed_batch, texts, model=req.model or None, task=req.task)
        return {
            "object": "list",
            "model": result.model,
            "data": [{"object": "embedding", "index": i, "embedding": v}
                     for i, v in enumerate(result.vectors)],
            "usage": {"prompt_tokens": 0, "total_tokens": 0},
            "x_sidecar": {"dimensions": result.dimensions,
                          "dedicated_model": result.dedicated,
                          "local": local.is_local(result.model),
                          "local_only": private.active()},
        }

    @app.post("/v1/rank")
    def rank(req: RankRequest, _: None = Depends(require_token)) -> dict:
        """Order candidates by similarity to a query. Not an OpenAI endpoint —
        it exists because ranking is what people actually want embeddings for,
        and doing it correctly needs the query and documents embedded with
        different task prefixes."""
        if req.local_only:
            private.require()
        return {"results": _op(sidecar.rank, req.query, req.candidates,
                               model=req.model or None, top_k=req.top_k)}

    def routed(req: Routed) -> str | None:
        """The model a request's `model` names, or None to leave the choice
        to the operation. Applies `local_only` on the way."""
        if req.local_only:
            private.require()
        name = req.model.strip()
        # A local name keeps the model on this machine. It does not forbid
        # the web search that answer and verify are for; `local_only` does.
        if name in choices.ALIASES:
            private.require_model_here()
            return _op(choices.resolve, name, cfg)
        if name in TIER_ALIASES:
            if sidecar.alias_for(name):
                private.require_model_here()
            return _op(sidecar.model_for, name)
        if name in BUDGET_ALIASES:
            # With no cloud key a budget lands on the pin, and on what it promises.
            if sidecar.alias_for(None, name):
                private.require_model_here()
            return _op(sidecar.model_for, None, name)
        if "/" not in name:
            return None
        _op(private.check_model, name, cfg)
        return name

    @app.post("/v1/answer")
    def op_answer(req: AskRequest, _: None = Depends(require_token)) -> dict:
        """Answer a question from live sources.

        Sits under /v1 alongside verify rather than in /ops: it is a headline
        capability, not a utility."""
        a = _op(sidecar.answer, req.question, query=req.query or None, model=routed(req),
                max_sources=req.max_sources, read_pages=req.read_pages, via=req.via)
        return a.__dict__

    @app.post("/ops/classify")
    def op_classify(req: ClassifyRequest, _: None = Depends(require_token)) -> dict:
        return {"results": _op(sidecar.classify, req.items, req.labels, multi=req.multi,
                               model=routed(req))}

    @app.post("/ops/extract")
    def op_extract(req: ExtractRequest, _: None = Depends(require_token)) -> dict:
        return {"fields": _op(sidecar.extract, req.text, req.fields, model=routed(req))}

    @app.post("/ops/extract-claims")
    def op_extract_claims(req: TextRequest, _: None = Depends(require_token)) -> dict:
        return {"claims": _op(sidecar.extract_claims, req.text, model=routed(req))}

    @app.post("/ops/fact-check")
    def op_fact_check(req: TextRequest, _: None = Depends(require_token)) -> dict:
        verdicts = _op(sidecar.fact_check, req.text, model=routed(req))
        return {
            "checked": len(verdicts),
            "contradicted": sum(1 for v in verdicts if v.verdict == "contradicted"),
            "results": [v.__dict__ for v in verdicts],
        }

    @app.post("/ops/search")
    def op_search(req: SearchRequest, _: None = Depends(require_token)) -> dict:
        if req.local_only:
            private.require()
        results = _op(sidecar.search, req.query, max_results=req.max_results, news=req.news,
                      exclude_domains=req.exclude_domains)
        return {"results": [r.__dict__ for r in results]}

    @app.post("/ops/read-url")
    def op_read_url(req: ReadRequest, _: None = Depends(require_token)) -> dict:
        if req.local_only:
            private.require()
        return {"url": req.url, "text": _op(sidecar.read_url, req.url, max_chars=req.max_chars)}

    @app.get("/usage/daily")
    def usage_daily(days: int = 30, _: None = Depends(require_token)) -> dict:
        from . import ledger
        return {"days": ledger.daily(days)}

    @app.get("/resolve-preview")
    def resolve_preview(tier: str = "balanced", budget: str = "",
                        _: None = Depends(require_token)) -> dict:
        """What this tier+budget would use, and why — without probing anything.

        The chat readout used to show only the cached resolution, which is
        both stale-looking and unhelpful: it tells you what was picked once,
        under conditions that may no longer hold, and says nothing about what
        would happen now. This returns the state *and* the candidate order, so
        the decision stops being a black box."""
        from . import picker

        pinned = cfg.tier_model(tier)
        # A budget named in the request passes over a local pin (model_for).
        if budget and cfg.has_cloud and local.is_local(pinned or ""):
            pinned = None
        budget = budget or cfg.default_budget
        cached = sidecar.resolved.get(f"{tier}:{budget}")

        try:
            candidates = picker.candidates(cfg, budget)
        except Exception:
            candidates = []
        if not cfg.has_cloud:
            # pick() drops cloud candidates without a key, so showing them
            # here would promise something that cannot happen.
            candidates = [c for c in candidates if local.is_local(c)]

        if pinned:
            state, model = "pinned", pinned
        elif cached:
            state, model = "cached", cached
        else:
            state, model = "unresolved", None

        return {
            "tier": tier,
            "budget": budget,
            "state": state,
            "model": model,
            "cloud_configured": cfg.has_cloud,
            "would_try": candidates[:6],
            "note": (
"Locked: the budget is ignored unless a request names one." if pinned else
                "No API key, so free means local models only." if budget == "free" and not cfg.has_cloud
                else "Needs an API key; nothing is eligible without one."
                if budget in ("cheap", "best") and not cfg.has_cloud else ""
            ),
        }

    @app.get("/local-models")
    def local_models(context: int = 8000, _: None = Depends(require_token)) -> dict:
        return {"models": sidecar.local_models(context_tokens=context)}

    # Never return the key itself — a loopback port is not a vault.
    from .config import mask_key as _mask

    @app.get("/config")
    def get_config(_: None = Depends(require_token)) -> dict:
        return {
            "cloud_configured": cfg.has_cloud,
            "key_preview": _mask(cfg.openrouter_api_key),
            "default_budget": cfg.default_budget,
            "ollama_host": cfg.ollama_host,
            # Names and addresses only; a server's API key is never returned.
            "local_servers": [{"name": s.name, "url": s.url} for s in local.servers(cfg)],
            "second_mac": ({"name": mac.name, "hosts": list(mac.hosts), "use": mac.use,
                            "wifi": mac.network} if (mac := macs.second(cfg)) else None),
            "search_provider": cfg.search_provider,
            "models": cfg.models,
        }

    def same_config(x_sidecar_config: str | None = Header(default=None)) -> None:
        """A CLI applying a setting says which config file it saved to. A
        daemon using a different file refuses, so a command run against one
        home (a test, a second install) cannot change another's settings.
        This is how an end-to-end run once set a real daemon's budget to
        `best`, and a paid model answered the next question."""
        if x_sidecar_config is None:
            return
        from pathlib import Path
        from . import config as config_mod
        try:
            same = Path(x_sidecar_config).expanduser().resolve() == config_mod.CONFIG_FILE.resolve()
        except OSError:
            same = False
        if not same:
            raise HTTPException(status_code=409,
                                detail="This daemon uses a different config file.")

    one_at_a_time = threading.Lock()

    def persist(*changed: str) -> bool:
        """Write the named settings to the config file, leaving the rest of
        it alone. The API key is never added: saving a budget must not also
        save a key the user chose to keep in memory."""
        from . import config as config_mod
        try:
            config_mod.save(cfg, only=changed)
            return True
        except OSError as e:
            logger.warning(f"could not save settings: {e}")
            return False

    @app.post("/config/api-key")
    def set_api_key(req: ApiKeyRequest, _: None = Depends(require_token),
                    __: None = Depends(same_config)) -> dict:
        """Set or clear the OpenRouter key on the running daemon.

        Applies immediately — the picker reads config at call time, so the
        next request can already route to cloud models. The response never
        echoes the key back, only a masked preview."""
        from . import catalogue, config as config_mod

        key = req.key.strip() or None
        cfg.openrouter_api_key = key
        # The catalogue was fetched (or not) under the old auth; drop the memo
        # so the next lookup reflects what this key can actually see.
        catalogue.forget()
        # Resolved tiers were chosen from a different candidate pool.
        sidecar._resolved.clear()

        persisted = False
        if req.persist:
            try:
                config_mod.save(cfg, include_api_key=True, only=("openrouter_api_key",))
                persisted = True
            except OSError as e:
                raise HTTPException(status_code=500, detail=f"Could not write config: {e}") from e

        return {
            "ok": True,
            "cloud_configured": cfg.has_cloud,
            "key_preview": _mask(key),
            "persisted": persisted,
        }

    @app.post("/config/budget")
    def set_budget(req: BudgetRequest, _: None = Depends(require_token), __: None = Depends(same_config)) -> dict:
        if req.budget not in BUDGET_ALIASES:
            raise HTTPException(status_code=400,
                                detail=f"Unknown budget {req.budget!r}. Expected one of {BUDGET_ALIASES}.")
        cfg.default_budget = req.budget
        sidecar._resolved.clear()
        return {"ok": True, "default_budget": cfg.default_budget,
                "persisted": persist("default_budget")}

    @app.post("/config/tier")
    def set_tier(req: TierRequest, _: None = Depends(require_token), __: None = Depends(same_config)) -> dict:
        """Set a tier's default model, or clear it (empty model) so the tier
        picks automatically by budget.

        Saved to the config file. It used to be runtime-only, on the theory
        that a click should not rewrite the config; in practice every setting
        on the dashboard silently reverting at the next restart was the worse
        surprise, and the panel is called Settings."""
        if req.tier not in TIER_ALIASES:
            raise HTTPException(status_code=400,
                                detail=f"Unknown tier {req.tier!r}. Expected one of {TIER_ALIASES}.")
        from . import config as config_mod
        persisted = True
        with one_at_a_time:
            try:
                saved = config_mod.pin(req.tier, req.model)
            except OSError as e:
                logger.warning(f"could not save settings: {e}")
                saved, persisted = {}, False
            # Another tier may have been changed in the file since the daemon
            # started. What the environment pins for this run stays.
            env = config_mod._from_env().get("models") or {}
            models = {**cfg.models, **{t: m for t, m in saved.items() if t not in env}}
            models.pop(req.tier, None)
            cfg.models = {**models, **({req.tier: req.model} if req.model else {})}
        sidecar._resolved.clear()
        return {"ok": True, "models": cfg.models, "persisted": persisted}

    @app.post("/config/local-servers")
    def set_local_servers(req: LocalServersRequest, _: None = Depends(require_token),
                          __: None = Depends(same_config)) -> dict:
        """Replace the declared local servers (`llm-sidecar local add/remove`
        applying its change to a running daemon). Not persisted here: the
        CLI has already written the file, and this daemon may have been
        started with a session-only key it must not write back."""
        for name, spec in req.servers.items():
            url = spec.get("url") if isinstance(spec, dict) else spec
            problem = local.check_entry(name, url if isinstance(url, str) else "")
            if problem:
                raise HTTPException(status_code=400, detail=f"{name}: {problem}")
        cfg.local_servers = dict(req.servers)
        sidecar._resolved.clear()
        return {"ok": True, "local_servers": [s.name for s in local.servers(cfg)]}

    @app.post("/config/second-mac")
    def set_second_mac(req: SecondMacRequest, _: None = Depends(require_token),
                       __: None = Depends(same_config)) -> dict:
        """`llm-sidecar mac` applying its change here. Not persisted, for the
        same reason as the local servers: the CLI has written the file."""
        if req.second_mac and macs.second(Config(second_mac=dict(req.second_mac))) is None:
            raise HTTPException(status_code=400, detail="second_mac needs `hosts` (a name or a list of "
                                "names), and may have a `name`, a `port` from 1 to 65535 and an `api_key` in text.")
        cfg.second_mac = dict(req.second_mac)
        macs.forget()
        sidecar._resolved.clear()
        mac = macs.second(cfg)
        return {"ok": True, "second_mac": mac.name if mac else None}

    @app.post("/config/chosen-models")
    def set_chosen_models(req: ChosenModelsRequest, _: None = Depends(require_token),
                          __: None = Depends(same_config)) -> dict:
        """`llm-sidecar mac choose` applying its choice here."""
        cfg.chosen_models = list(req.models)
        sidecar._resolved.clear()
        return {"ok": True, "chosen_models": cfg.chosen_models}

    @app.post("/ops/summarise")
    def summarise(req: SummariseRequest, _: None = Depends(require_token)) -> dict:
        model = routed(req)
        return {"summary": _op(sidecar.summarise, req.text, style=req.style,
                               focus=req.focus, model=model)}

    @app.get("/searxng/status")
    def searxng_status(_: None = Depends(require_token)) -> dict:
        """The SearXNG instance, and whether search actually works — two
        questions, because an instance can answer while search still falls
        back."""
        from . import searxng_native
        from .search import searxng as provider
        from .search import health
        provider._probe_cache.pop(cfg.searxng_url, None)
        out = {"url": cfg.searxng_url, "answering_json": provider.available(cfg)}
        try:
            out["native"] = searxng_native.status(cfg)
        except Exception as e:
            out["native"] = {"error": str(e)[:200]}
        try:
            out["health"] = health(cfg)
        except Exception as e:
            out["health"] = {"state": "unknown", "message": str(e)[:200]}
        return out

    @app.get("/changelog")
    def changelog(since: str = "", _: None = Depends(require_token)) -> dict:
        """What changed, for consumers that are not MCP clients.

        `since` is the version the caller integrated against. The point of
        serving this rather than publishing it is that a consumer can ask
        instead of waiting to be told — see changes.py."""
        from . import changes
        return changes.since(since or None)

    @app.get("/v1/images/profiles")
    def image_profiles(_: None = Depends(require_token)) -> dict:
        """The profile table. A caller picks a name from here rather than
        hardcoding a model, steps and quantisation of its own."""
        from .images import profiles as image_profiles_mod
        return {"profiles": image_profiles_mod.describe()}

    @app.get("/v1/images/status")
    def image_status(_: None = Depends(require_token)) -> dict:
        from . import images as images_mod
        try:
            return images_mod.status()
        except Exception as e:
            return {"available": False, "detail": str(e)[:200]}

    @app.post("/v1/images/generate")
    def image_generate(req: ImageRequestBody, _: None = Depends(require_token)) -> dict:
        """Generate one image.

        Synchronous, and deliberately so for now: generation is serialised
        machine-wide anyway, so a job id would hand back a ticket for a queue
        of one. The honest shape is a slow request — callers should expect
        20s to several minutes and set their timeouts accordingly."""
        from . import images as images_mod

        def refuse(status: int, e: Exception, retry_after: int | None = None):
            # The exception type goes in a header because an HTTP status
            # cannot separate a licence refusal from a bad profile name, and
            # a library-mode caller delegating to this route needs to re-raise
            # the same class rather than parse prose. `detail` stays a plain
            # string so existing clients are unaffected.
            headers = {images_mod.ERROR_HEADER: type(e).__name__}
            if retry_after:
                headers["Retry-After"] = str(retry_after)
            return HTTPException(status_code=status, detail=str(e), headers=headers)

        try:
            # allow_daemon=False, or this route would call itself: the
            # library path delegates to the daemon when one is reachable,
            # and inside the daemon one always is.
            result = images_mod.generate(
                images_mod.ImageRequest(**req.model_dump()), allow_daemon=False,
            )
        except images_mod.ImageUnavailable as e:
            raise refuse(501, e) from e
        except (images_mod.LicenceError, images_mod.ProfileError) as e:
            raise refuse(400, e) from e
        except images_mod.OutOfMemory as e:
            raise refuse(507, e) from e
        except (images_mod.MemoryBusy, images_mod.EngineFault) as e:
            # 503 + Retry-After: the job is fine, the machine is busy. A
            # pipeline should wait and retry, not give up or fall back.
            raise refuse(503, e, e.retry_after_s) from e
        except Exception as e:
            logger.exception("image generation failed")
            raise refuse(500, e) from e
        return result.__dict__

    @app.post("/v1/images/prepare")
    def image_prepare(req: ImagePrepareBody, _: None = Depends(require_token)) -> dict:
        """Save a quantised copy of a profile's model, so later loads skip
        the full-precision peak. Slow (minutes) and needs the memory a cold
        load does, once."""
        from . import images as images_mod

        def refuse(status: int, e: Exception, retry_after: int | None = None):
            headers = {images_mod.ERROR_HEADER: type(e).__name__}
            if retry_after:
                headers["Retry-After"] = str(retry_after)
            return HTTPException(status_code=status, detail=str(e), headers=headers)

        try:
            return images_mod.prepare(req.profile, wait_for_memory_s=req.wait_for_memory_s,
                                      measure=req.measure, allow_daemon=False)
        except images_mod.ImageUnavailable as e:
            raise refuse(501, e) from e
        except images_mod.ProfileError as e:
            raise refuse(400, e) from e
        except images_mod.OutOfMemory as e:
            raise refuse(507, e) from e
        except (images_mod.MemoryBusy, images_mod.EngineFault) as e:
            raise refuse(503, e, e.retry_after_s) from e
        except images_mod.ImageError as e:
            raise refuse(400, e) from e
        except Exception as e:
            logger.exception("image prepare failed")
            raise refuse(500, e) from e

    @app.get("/claude-cli/status")
    def claude_cli_status(_: None = Depends(require_token)) -> dict:
        """Installed / enabled / signed in for the claude/ provider.

        Its own endpoint rather than part of /status because the auth check
        costs a real model call, and /status is polled by the dashboard."""
        from . import claude_cli
        try:
            return claude_cli.check(cfg)
        except Exception as e:
            return {"enabled": cfg.claude_cli_enabled, "detail": str(e)[:200]}

    @app.post("/config/images-yield")
    def set_images_yield(req: ImagesYieldRequest, _: None = Depends(require_token),
                         __: None = Depends(same_config)) -> dict:
        """Whether an idle image model gives way to a local language model."""
        cfg.images_yield = bool(req.enabled)
        persist("images_yield")
        return {"enabled": cfg.images_yield}

    @app.post("/config/claude-cli")
    def set_claude_cli(req: ClaudeCliRequest, _: None = Depends(require_token), __: None = Depends(same_config)) -> dict:
        """Turn the claude/ provider on or off on the running daemon."""
        from . import claude_cli
        cfg.claude_cli_enabled = bool(req.enabled)
        if req.path is not None:
            cfg.claude_cli_path = req.path or None
        persist("claude_cli_enabled", *(("claude_cli_path",) if req.path is not None else ()))
        return {
            "enabled": cfg.claude_cli_enabled,
            "installed": claude_cli.binary(cfg) is not None,
            "models": [m.id for m in claude_cli.models(cfg)],
        }

    @app.get("/allowances")
    def allowances(refresh: bool = False, _: None = Depends(require_token)) -> dict:
        """What each provider has left. `refresh=true` re-reads OpenRouter
        now and spends one tiny claude/ call for the subscription windows;
        without it this is cheap enough to poll."""
        return sidecar.allowances(refresh=refresh)

    @app.post("/config/claude-api")
    def set_claude_api(req: ClaudeApiRequest, _: None = Depends(require_token), __: None = Depends(same_config)) -> dict:
        """Turn the claude-api/ provider on or off, or change its allowance
        or renewal day. Saved to the config file."""
        from . import claude_api
        if req.enabled is not None:
            cfg.claude_api_enabled = bool(req.enabled)
        if req.monthly_credit_usd is not None:
            cfg.claude_api_monthly_credit_usd = max(0.0, float(req.monthly_credit_usd))
        if req.reset_day is not None:
            cfg.claude_api_reset_day = min(31, max(1, int(req.reset_day)))
        persist(*(name for name, value in (
            ("claude_api_enabled", req.enabled),
            ("claude_api_monthly_credit_usd", req.monthly_credit_usd),
            ("claude_api_reset_day", req.reset_day)) if value is not None))
        return {**claude_api.check(cfg), **claude_api.spend(cfg),
                "models": [m.id for m in claude_api.models(cfg)]}

    @app.get("/status")
    def status(_: None = Depends(require_token)) -> dict:
        """Everything about this sidecar: hardware, local model fit, search
        provider, resolved tiers, cache size, 30-day spend."""
        return sidecar.status()

    @app.get("/usage")
    def usage(days: int | None = None, _: None = Depends(require_token)) -> dict:
        return sidecar.usage(days)

    @app.post("/cache/clear")
    def cache_clear(_: None = Depends(require_token)) -> dict:
        from . import cache as cache_mod
        return {"removed": cache_mod.clear()}

    @app.post("/v1/verify")
    def verify(req: VerifyRequest, _: None = Depends(require_token)) -> dict:
        """Grounded fact-checking. Not part of the chat-completions standard —
        it's the capability the daemon exists to share, so it gets an endpoint
        alongside the compatibility surface."""
        try:
            verdicts = sidecar.verify(req.claims, model=routed(req))
        except HTTPException:
            raise
        except Exception as e:
            if not isinstance(e, SidecarError):
                logger.exception("verify failed")
            raise failure(e) from e
        return {"results": [v.__dict__ for v in verdicts]}

    @app.get("/v1/models")
    def list_models(_: None = Depends(require_token)) -> dict:
        """Catalogue in the standard listing shape, so tools that populate a
        model dropdown from this endpoint work. The aliases are listed first
        because they're the ones worth choosing."""
        data = [
            {"id": a, "object": "model", "owned_by": "llm-sidecar", "created": 0}
            for a in ("auto",) + TIER_ALIASES + BUDGET_ALIASES
        ]
        local_names = []
        for alias in choices.ALIASES:
            try:
                model = choices.resolve(alias, cfg)
            except SidecarError:
                continue        # not offered when there is nothing behind it
            local_names.append({"id": alias, "object": "model", "owned_by": "llm-sidecar",
                                "created": 0, "resolves_to": model})
        data += local_names
        for m in sidecar.models():
            if local.is_server_model(m.id):
                owner = local.split(m.id)[0]
            elif m.is_local:
                owner = "ollama"
            elif m.id.startswith("claude/"):
                owner = "claude-cli"
            elif m.id.startswith("claude-api/"):
                owner = "anthropic"
            else:
                owner = "openrouter"
            data.append({
                "id": m.id,
                "object": "model",
                "owned_by": owner,
                "created": 0,
                "context_length": m.context_length,
                # Lets a client group these without knowing server names.
                **({"local_server": True} if local.is_server_model(m.id) else {}),
                **({"vision": True} if m.vision else {}),
            })
        return {"object": "list", "data": data}

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatRequest, _: None = Depends(require_token)):
        if not req.messages:
            raise HTTPException(status_code=400, detail="`messages` must not be empty.")

        if req.local_only:
            private.require()
        target = resolve_target(req.model)
        if target.get("model") in choices.ALIASES:
            private.require()
            # Missing is a status, not half a stream.
            _op(choices.resolve, target["model"], cfg)
        elif private.active() and "model" in target:
            # Refused here so a stream fails with a status, not half-way in.
            _op(private.check_model, target["model"], cfg)
        if req.budget and "model" not in target:
            if req.budget not in BUDGET_ALIASES:
                raise HTTPException(status_code=400, detail=f"Unknown budget {req.budget!r}.")
            target["budget"] = req.budget
        if req.tier and "model" not in target:
            if req.tier not in TIER_ALIASES:
                raise HTTPException(status_code=400, detail=f"Unknown tier {req.tier!r}.")
            target["tier"] = req.tier
        if "model" not in target and (pin := sidecar.alias_for(target.get("tier"), target.get("budget"))):
            # A tier pinned to a local name is that name, promises and all.
            target = {"model": pin}
            private.require()
            _op(choices.resolve, pin, cfg)
        if any(not isinstance(m.get("role"), str) for m in req.messages):
            raise HTTPException(status_code=400, detail="Every message needs a `role`.")
        for m in req.messages:
            # Null is what an assistant's message holds beside its tool calls.
            said = m.get("content")
            if not (said is None or isinstance(said, str) or isinstance(said, list)
                    and all(isinstance(p, dict) and isinstance(p.get("type"), str) for p in said)):
                raise HTTPException(status_code=400, detail="A message's `content` is text or a list of parts, "
                                                            "each with a `type`.")
        if not isinstance(req.extras().get("chat_template_kwargs", {}), dict):
            raise HTTPException(status_code=400, detail="`chat_template_kwargs` is an object.")
        msgs = req.messages
        extras = req.extras()
        created = int(time.time())
        rid = f"chatcmpl-{uuid.uuid4().hex[:24]}"

        if req.stream:
            return StreamingResponse(
                _stream_body(sidecar, rid, created, msgs, target, req, private.active()),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
            )

        try:
            completion = sidecar.complete(
                messages=msgs,
                max_tokens=req.limit(),
                temperature=req.temperature,
                operation="daemon",
                response_format=req.response_format,
                extra=extras,
                fallback=req.fallback,
                **target,
            )
        except Exception as e:
            if not isinstance(e, SidecarError | NoWorkingModel):
                logger.exception("completion failed")
            raise failure(e) from e

        return {
            "id": rid,
            "object": "chat.completion",
            "created": created,
            "model": completion.model,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    # Null, not "", beside tool calls: that is the format,
                    # and some clients take "" for an answer.
                    "content": completion.text or (None if completion.tool_calls else ""),
                    **({"tool_calls": completion.tool_calls} if completion.tool_calls else {}),
                    **({"reasoning_content": completion.reasoning} if completion.reasoning else {}),
                },
                "finish_reason": completion.finish_reason,
            }],
            "usage": {
                "prompt_tokens": completion.usage.prompt_tokens,
                "completion_tokens": completion.usage.completion_tokens,
                "total_tokens": completion.usage.total_tokens,
            },
            # Non-standard, additive: the receipt. Clients ignore what they
            # don't recognise, and it's the whole reason to route through here.
            "x_sidecar": {
                "cost_usd": completion.usage.cost_usd,
                "local": completion.is_local,
                "cached": completion.cached,
                "latency_s": completion.latency_s,
                "requested_model": req.model,
                **({"served_by": completion.served_by} if completion.served_by else {}),
                # Proof the rule was applied: a daemon too old to know the
                # field ignores it and does not send this back.
                "local_only": private.active(),
            },
        }

    return app


async def _stream_body(sidecar, rid, created, msgs, target, req, keep_local):
    """SSE chunks in the standard streaming shape, terminated by [DONE].

    `keep_local` is passed in because this runs after the endpoint has
    returned, outside its context: a rule set there is not set here."""
    if keep_local:
        private.require()
    def chunk(delta: dict, model: str, finish: str | None = None,
              error: dict | None = None, receipt: dict | None = None) -> str:
        payload = {
            "id": rid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            **({"error": error} if error else {}),
            **({"x_sidecar": receipt} if receipt else {}),
        }
        return f"data: {json.dumps(payload)}\n\n"

    model = "unknown"
    try:
        extras = req.extras()
        name = target.get("model")
        tools = bool(extras.get("tools"))
        if name in choices.ALIASES:
            other = choices.fallback_for(name) if req.fallback else None
            attempts = [n for n in (name, other) if n]
        else:
            attempts = [name]

        for i, attempt in enumerate(attempts):
            answered = False
            try:
                if attempt in choices.ALIASES:
                    model = choices.resolve(attempt, sidecar.config)
                else:
                    model = attempt or sidecar.model_for(
                        target.get("tier"), target.get("budget"), tools=tools,
                        fallback=req.fallback)
                # sidecar.stream is given the id, so it cannot know to do this.
                alias = attempt if attempt in choices.ALIASES else ""
                if not i:
                    yield chunk({"role": "assistant", "content": ""}, model)
                usage, elsewhere = None, ""
                finish = "stop"
                async for ev in sidecar.stream(
                    messages=msgs,
                    max_tokens=req.limit(),
                    temperature=req.temperature,
                    model=model,
                    operation="daemon-stream",
                    response_format=req.response_format,
                    extra=extras,
                ):
                    if ev["type"] == "token":
                        answered = True
                        yield chunk({"content": ev["text"]}, model)
                    elif ev["type"] == "reasoning":
                        answered = True
                        yield chunk({"reasoning_content": ev["text"]}, model)
                    elif ev["type"] == "tool_calls":
                        # The provider's fragments as they came: id and name once,
                        # then the arguments in pieces, each tagged with its index.
                        answered = True
                        yield chunk({"tool_calls": ev["delta"]}, model)
                    elif ev["type"] == "finish":
                        finish, elsewhere = ev["reason"], ev.get("served_by", "")
                    elif ev["type"] == "usage":
                        usage, elsewhere = ev["usage"], ev.get("served_by", "")
                await run_in_threadpool(choices.release, alias, model, sidecar.config)
                break
            except private.LocalOnlyError:
                raise
            except Exception:
                # Once part of an answer is out, another model cannot take over.
                if answered or i == len(attempts) - 1:
                    raise
                logger.warning(f"{attempt} failed; falling back", exc_info=True)

        receipt = {
            "cost_usd": usage.cost_usd if usage else 0.0 if local.is_local(model) else None,
            "local": local.is_local(model),
            "local_only": private.active(),
            "streamed": True,
            **({"served_by": elsewhere} if elsewhere else {}),
        }
        # A server that does not count tokens gets no usage frame, but the
        # receipt is also the proof of `local_only`, so it goes here instead.
        yield chunk({}, model, finish=finish, receipt=None if usage else receipt)

        # A final frame carrying the receipt. The streaming format has no slot
        # for cost, and dropping it meant a streamed reply arrived with no way
        # to know what it spent — which is the one thing routing through here
        # is supposed to tell you. Clients that don't expect it see a chunk
        # with no choices and ignore it, which is the documented behaviour for
        # the usage frame OpenAI itself emits.
        if usage:
            yield "data: " + json.dumps({
                "id": rid, "object": "chat.completion.chunk", "created": created,
                "model": model, "choices": [],
                "usage": {
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                },
                "x_sidecar": receipt,
            }) + "\n\n"
    except Exception as e:
        logger.exception("stream failed")
        # The status line is long gone by now, so an error can only be
        # delivered in-band. Emit it as a final chunk rather than truncating
        # silently, which would look like a successful empty answer.
        # The text is for people and for apps that already look for it;
        # `error` is for programs.
        said = server_said(e) or str(e) or f"{model}: {type(e).__name__}"
        yield chunk({"content": f"\n\n[llm-sidecar error: {str(e) or said}]"}, model, finish="stop",
                    error={"code": error_code(e) or "failed", "message": said})
    yield "data: [DONE]\n\n"


app = create_app()


def _hide_image_key(record) -> bool:
    """Keep ?t= (see phone.image_key) out of the access log, also where the
    name is spelled with a %."""
    def hide(m: re.Match) -> str:
        return f"{m[1]}{m[2]}=…" if unquote_plus(m[2]) == "t" else m[0]
    if isinstance(record.args, tuple):
        record.args = tuple(re.sub(r"([?&])([^=&\s]+)=[^&\s]*", hide, a) if isinstance(a, str) else a
                            for a in record.args)
    return True


def _port_free(host: str, port: int) -> bool:
    import errno
    import socket

    try:
        socket.create_server((host, port)).close()
    except OSError as e:
        # Anything else (an odd host name, say) is for uvicorn to report.
        return e.errno != errno.EADDRINUSE and getattr(e, "winerror", None) != 10048
    return True


def main(no_ui: bool = False, port: int | None = None) -> None:
    import uvicorn

    from . import config as config_mod

    cfg = config_mod.load()
    if no_ui:
        cfg.ui_enabled = False
    if port:
        cfg.daemon_port = port

    logging.basicConfig(level=logging.INFO)
    logging.getLogger("uvicorn.access").addFilter(_hide_image_key)
    if not _port_free(cfg.daemon_host, cfg.daemon_port):
        raise SystemExit(
            f"Port {cfg.daemon_port} on {cfg.daemon_host} is already taken, perhaps by a "
            "sidecar that is already running. Stop that, or choose another with "
            "--port or LLM_SIDECAR_PORT.")
    from . import service
    service.trim_logs()
    base = f"http://{cfg.daemon_host}:{cfg.daemon_port}"
    logger.info(
        f"llm-sidecar API on {base}/v1 "
        f"(cloud={'yes' if cfg.has_cloud else 'no'}, budget={cfg.default_budget})"
    )
    logger.info(f"dashboard on {base}" if cfg.ui_enabled else "dashboard disabled")
    app = create_app(cfg)
    # Only for a real daemon, not create_app in tests: it restarts the native
    # SearXNG when it stops answering.
    from . import searxng_native
    searxng_native.start_healer(cfg)
    uvicorn.run(app, host=cfg.daemon_host, port=cfg.daemon_port, log_level="info")


if __name__ == "__main__":
    main()
