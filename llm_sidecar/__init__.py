"""llm-sidecar — a local capability sidecar for AI tooling.

One process that any tool on the machine can lean on for:
  - inference that routes itself (local Ollama, free cloud, paid cloud) and
    only ever hands back a model verified to be answering right now
  - web search that upgrades from keyless DuckDuckGo to self-hosted SearXNG
    without the caller knowing
  - grounded claim verification with citations
  - bounded structured work: summarise, classify, extract

Typical use:

    from llm_sidecar import Sidecar

    sc = Sidecar()
    print(sc.complete("Explain CRDTs in two sentences").text)
    print(sc.verify(["The Eiffel Tower is in Berlin"]))
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import AsyncIterator, Iterable
from urllib.parse import urlparse

from . import (
    answer as answer_mod,
    cache,
    catalogue,
    claude_api,
    claude_cli,
    client,
    config as config_mod,
    hardware,
    ledger,
    local,
    ops,
    picker,
    private,
    verify as verify_mod,
)
from . import choices, macs
from .config import Config
from .private import LocalOnlyError, local_only
from .types import (
    Answer,
    ClaimVerdict,
    Embedding,
    Completion,
    ModelInfo,
    NoWorkingModel,
    Pick,
    SearchResult,
    SidecarError,
    Usage,
)

logger = logging.getLogger("llm_sidecar")

__version__ = "0.17.10"

__all__ = [
    "Sidecar",
    "LocalOnlyError",
    "local_only",
    "Answer",
    "Embedding",
    "Config",
    "Completion",
    "Usage",
    "ModelInfo",
    "Pick",
    "SearchResult",
    "ClaimVerdict",
    "SidecarError",
    "NoWorkingModel",
    "__version__",
]


def _is_claude(model: str) -> bool:
    """claude/ or claude-api/: neither takes a temperature, so neither can be
    cached as deterministic."""
    return bool(model) and model.startswith((claude_cli.PREFIX, claude_api.PREFIX))


def _json_schema(schema: dict) -> dict:
    """Wrap a bare JSON schema in the response_format envelope both providers
    expect. Callers pass the schema they care about, not the boilerplate."""
    return {
        "type": "json_schema",
        "json_schema": {"name": "response", "strict": True, "schema": schema},
    }


class Sidecar:
    """The facade. Holds config and a resolved-model cache; everything else
    lives in the modules and stays independently importable."""

    def __init__(self, config: Config | None = None, caller: str = "", **overrides):
        self.config = config or config_mod.load(**overrides)
        # Your app's name, recorded against its calls in the usage log.
        self.caller = caller
        # Resolved "tier:budget" -> (model id, when it was verified).
        #
        # Budget is part of the key on purpose: a request for the `best`
        # budget must not be served the model a previous `free` request
        # resolved to. Getting a cheap model when you asked for an expensive
        # one is a silent wrong answer, which is worse than a slow one.
        #
        # The timestamp is there because a pretest proves a model worked
        # *then*. Free tiers do not stay working, so entries expire.
        self._resolved: dict[str, tuple[str, float]] = {}
        self._failed: set[str] = set()
        # The daemon shares one Sidecar across FastAPI's threadpool, so this
        # state is touched concurrently. Only the bookkeeping is guarded —
        # the pick itself happens outside the lock, because it makes network
        # calls and holding a lock across those would serialise every request
        # behind the slowest cold start.
        self._lock = threading.Lock()

    # ── model resolution ──────────────────────────────────────────────────

    @property
    def resolved(self) -> dict[str, str]:
        """What each tier:budget combination has resolved to so far."""
        with self._lock:
            return {k: v[0] for k, v in self._resolved.items()}

    def alias_for(self, tier: str | None = None, budget: str | None = None) -> str | None:
        """The local name (choices.py) this tier is pinned to, when the pin
        applies. A request that lands on one is asking for all it means, so
        the caller has to treat it as if that name had been sent."""
        pinned = self.config.tier_model(tier or self.config.default_tier)
        if pinned not in choices.ALIASES:
            return None
        return None if budget and self.config.has_cloud and not private.model_here() else pinned

    def model_for(self, tier: str | None = None, budget: str | None = None,
                  tools: bool = False, fallback: bool = False) -> str:
        """The model id this tier resolves to — a pin if configured, else a
        freshly verified pick. `tools` asks for one that accepts tool
        definitions, which is resolved and remembered separately.

        Naming a `budget` asks for that budget: a local pin does not override
        it, and `free` means a free cloud model when there is a cloud key.
        `fallback` lets `free` use a local model if no free one works."""
        asked = bool(budget)
        tier = tier or self.config.default_tier
        budget = budget or self.config.default_budget
        pinned = self.config.tier_model(tier)
        here = private.model_here()
        if pinned in choices.ALIASES:
            if self.alias_for(tier, budget if asked else None):
                return choices.resolve(pinned, self.config)
            pinned = None
        skip_pin = asked and not here and self.config.has_cloud and local.is_local(pinned or "")
        if pinned and not skip_pin and not (here and private.why_not(pinned, self.config)):
            return pinned
        if here:
            budget = "free"     # the only budget that has local models in it

        cloud_only = (asked and not here and not fallback and budget == "free"
                      and self.config.has_cloud)
        key = (f"{tier}:{budget}" + (":tools" if tools else "") + (":local" if here else "")
               + (":cloud" if cloud_only else ""))
        with self._lock:
            hit = self._resolved.get(key)
            if hit and (time.time() - hit[1]) < self.config.resolution_ttl_seconds:
                return hit[0]
            excluded = set(self._failed)

        if cloud_only:
            excluded |= set(choices.installed(self.config))
        chosen = picker.pick(self.config, budget, exclude=excluded, tier=tier,
                             tools=tools).model_id

        with self._lock:
            # Another thread may have resolved this key while we were probing.
            # Defer to it rather than overwriting: both models were verified,
            # and churning the choice would scatter requests across models for
            # no benefit.
            existing = self._resolved.get(key)
            if existing and (time.time() - existing[1]) < self.config.resolution_ttl_seconds:
                return existing[0]
            self._resolved[key] = (chosen, time.time())
        return chosen

    def pool(self, budget: str | None = None) -> dict[str, Pick]:
        """Three distinct verified models mapped to tiers, for parallel work."""
        budget = budget or self.config.default_budget
        with self._lock:
            excluded = set(self._failed)
        picks = picker.pick_pool(self.config, budget, exclude=excluded)
        now = time.time()
        with self._lock:
            self._resolved.update({f"{t}:{budget}": (p.model_id, now) for t, p in picks.items()})
        return picks

    def _rotate(self, model: str) -> None:
        """Mark a model dead for this process so the next pick skips it."""
        with self._lock:
            self._failed.add(model)
            self._resolved = {k: v for k, v in self._resolved.items() if v[0] != model}

    # ── inference ─────────────────────────────────────────────────────────

    def complete(
        self,
        prompt: str | None = None,
        *,
        messages: Iterable[dict] | None = None,
        tier: str | None = None,
        budget: str | None = None,
        model: str | None = None,
        system: str | None = None,
        max_tokens: int = 1000,
        temperature: float = 0.7,
        operation: str = "complete",
        web: bool = False,
        web_results: int = 5,
        schema: dict | None = None,
        response_format: dict | None = None,
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
        extra: dict | None = None,
        local_only: bool = False,
        fallback: bool = False,
    ) -> Completion:
        """A completion. Pass `messages` for a real conversation, or
        `prompt`/`system` for the one-shot case. Give a `model` to pin one, or
        a `tier`/`budget` to let it resolve.

        `tools` offers the model functions in the OpenAI shape; what it asks
        to call comes back in `tool_calls`, and running them is the caller's
        job. `extra` is any other request field to pass on (stop, seed, top_p;
        see client.REQUEST_FIELDS).

        `local_only=True` calls only a model on this machine, or raises
        LocalOnlyError (see private.py).

        On a hard failure from an auto-picked model we rotate to a different
        verified model and try once more — the client has already exhausted
        its own backoff by then, so the model itself is the problem."""
        msgs = client.build_messages(prompt, system, messages)
        # `schema` is the convenience form — a bare JSON schema, wrapped here.
        # `response_format` is the wire form, which the HTTP layer already has
        # from the client and should not have to unwrap and rebuild.
        if response_format is None and schema:
            response_format = _json_schema(schema)

        extra = client.request_extras({"tools": tools, "tool_choice": tool_choice,
                                       **(extra or {})})
        wants_tools = bool(extra.get("tools"))
        model = model or self.alias_for(tier, budget)
        if local_only:
            kwargs = dict(messages=msgs, tier=tier, budget=budget, model=model,
                          max_tokens=max_tokens, temperature=temperature, operation=operation,
                          web=web, web_results=web_results, response_format=response_format,
                          tools=tools, tool_choice=tool_choice, extra=extra, fallback=fallback)
            with private.local_only():
                return self.complete(**kwargs)
        if model in choices.ALIASES:
            kwargs = dict(messages=msgs, max_tokens=max_tokens, temperature=temperature,
                          operation=operation, web=web, web_results=web_results,
                          response_format=response_format, tools=tools,
                          tool_choice=tool_choice, extra=extra)
            def ask(alias: str) -> Completion:
                chosen = choices.resolve(alias, self.config)
                try:
                    return self.complete(model=chosen, **kwargs)
                finally:
                    choices.release(alias, chosen, self.config)

            with private.local_only():
                try:
                    return ask(model)
                except LocalOnlyError:
                    raise
                except Exception:
                    other = choices.fallback_for(model) if fallback else None
                    if not other:
                        raise
                    return ask(other)
        if web:
            private.forbid("web retrieval")
        chosen = model or self.model_for(tier, budget, tools=wants_tools, fallback=fallback)
        # Before the cache: a cached cloud answer is still a cloud model's.
        private.check_model(chosen, self.config)
        # Web-retrieving calls are never cached: the whole reason to pay for
        # retrieval is that the answer might have changed since last time.
        #
        # Nor is a call that offers tools. Its answer is an instruction to
        # do something, and the caller expects each one to be fresh.
        #
        # Neither are claude/ calls. The cache's contract is that it only
        # stores deterministic requests, which it decides from temperature —
        # and the CLI has no temperature flag, so temperature=0 does not mean
        # there what it means everywhere else. Storing those under a
        # "deterministic" key would also keep serving answers after a
        # subscription expired, hiding the one error the user must see.
        cacheable = not web and not _is_claude(chosen) and not wants_tools
        shape = {**extra, **({"response_format": response_format} if response_format else {})}
        hit = (cache.get_completion(self.config, msgs, chosen, max_tokens, temperature, shape)
               if cacheable else None)
        # Nor may a private request be handed what another Mac wrote.
        # An entry from before this was recorded does not say.
        if hit is not None and not (hit.get("served_by", "unknown") and private.model_here()):
            done = Completion(
                text=hit["text"], model=hit["model"],
                usage=Usage(**hit["usage"]), cached=True, served_by=hit.get("served_by", ""),
            )
            self._record(done, operation)
            return done

        try:
            done = client.complete(
                msgs, chosen, self.config, max_tokens=max_tokens,
                temperature=temperature, web=web, web_results=web_results,
                response_format=response_format, extra=extra,
                # An explicitly named model is the only one we can't replace.
                retry_on_throttle=bool(model),
            )
        except Exception:
            if model:  # explicitly pinned — the caller meant that model
                raise
            self._rotate(chosen)
            other = self.model_for(tier, budget, tools=wants_tools, fallback=fallback)
            done = client.complete(msgs, other, self.config, max_tokens=max_tokens,
                                   temperature=temperature, web=web, web_results=web_results,
                                   response_format=response_format, extra=extra)

        if not cacheable:
            self._record(done, operation)
            return done

        cache.put_completion(self.config, msgs, done.model, max_tokens, temperature, {
            "text": done.text, "model": done.model, "usage": done.usage.__dict__,
            "served_by": done.served_by,
        }, shape)
        self._record(done, operation)
        return done

    async def stream(
        self,
        prompt: str | None = None,
        *,
        messages: Iterable[dict] | None = None,
        tier: str | None = None,
        budget: str | None = None,
        model: str | None = None,
        system: str | None = None,
        max_tokens: int = 1000,
        temperature: float = 0.7,
        operation: str = "stream",
        response_format: dict | None = None,
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
        extra: dict | None = None,
        local_only: bool = False,
    ) -> AsyncIterator[dict]:
        """Token stream. Yields {"type": "token"|"usage", ...}, and for a
        model that thinks or calls tools, "reasoning", "tool_calls" and
        "finish" events as well (see client.stream).

        Wraps the client generator rather than returning it directly so the
        call still lands in the ledger. It didn't before, which meant every
        streamed call was invisible to usage and spend tracking — the numbers
        were quietly wrong rather than merely incomplete.

        Streams deliberately do not consult the completion cache: replaying
        stored tokens is a different feature, and a cache hit here would have
        to fake the timing to look like a stream."""
        msgs = client.build_messages(prompt, system, messages)
        extra = client.request_extras({"tools": tools, "tool_choice": tool_choice,
                                       **(extra or {})})
        model = model or self.alias_for(tier, budget)
        # Checked here, in a block that closes before the first yield: a rule
        # left set across a yield would leak into the caller's own context.
        alias = model if model in choices.ALIASES else ""
        # The generator below has not started by then, so it is run under the
        # rule as well.
        keep_here = private.active() or local_only or bool(alias)
        with private.local_only(keep_here):
            if alias:
                model = choices.resolve(alias, self.config)
            chosen = model or self.model_for(tier, budget, tools=bool(extra.get("tools")))
            private.check_model(chosen, self.config)
            private.check_messages(msgs)

        started = time.time()
        usage: Usage | None = None
        try:
            async for event in private.stream(client.stream(
                msgs, chosen, self.config,
                max_tokens=max_tokens, temperature=temperature,
                response_format=response_format, extra=extra,
            ), keep_here):
                if event["type"] == "usage":
                    usage = event["usage"]
                yield event
        finally:
            if alias:
                await asyncio.to_thread(choices.release, alias, chosen, self.config)
            # In a finally block so an abandoned or failed stream still records
            # the tokens it burned before stopping.
            self._record(
                Completion(text="", model=chosen, usage=usage or Usage(),
                           latency_s=round(time.time() - started, 3)),
                operation,
            )

    def complete_json(
        self,
        prompt: str,
        *,
        system: str | None = None,
        tier: str | None = None,
        budget: str | None = None,
        model: str | None = None,
        max_tokens: int = 2000,
        operation: str = "complete",
        attempts: int = 2,
        schema: dict | None = None,
    ) -> tuple[dict, Completion]:
        """A completion that must parse as a JSON object.

        Structured output is a capability, and not every model has it. Several
        capable free models are reasoning models that narrate a scratchpad and
        never reach the object — raising the token ceiling only buys them more
        room to ramble. So an unparseable response is treated exactly like a
        rate limit: mark the model unusable for this process and try the next
        verified one.

        Returns (parsed, completion). Raises SidecarError if no model managed
        it, rather than handing back a plausible-looking empty answer."""
        from .ops import parse_json_response

        last = None
        for attempt in range(max(1, attempts)):
            done = self.complete(
                prompt, system=system, tier=tier, budget=budget, model=model,
                temperature=0.0, max_tokens=max_tokens, operation=operation,
                schema=schema,
            )
            try:
                return parse_json_response(done.text), done
            except SidecarError as e:
                last = e
                logger.warning(
                    f"{done.model} did not return JSON for {operation!r}"
                    + ("" if model else "; rotating to another model")
                )
                if model:
                    break          # pinned by the caller — nothing to rotate to
                self._rotate(done.model)
        raise SidecarError(
            f"No available model produced valid JSON for {operation!r} after "
            f"{attempts} attempt(s). Last error: {last}"
        )

    async def acomplete(self, prompt: str | None = None, **kwargs) -> Completion:
        """`complete` off the event loop.

        The underlying call is blocking httpx, so this hands it to a thread
        rather than pretending to be async. That's still the right primitive:
        it means an async caller can gather() a hundred completions without
        blocking the loop, which is the case that actually matters."""
        return await asyncio.to_thread(self.complete, prompt, **kwargs)

    def complete_many(
        self,
        prompts: list[str],
        *,
        max_workers: int | None = None,
        **kwargs,
    ) -> list[Completion]:
        """Several completions concurrently, results in input order.

        A failed prompt yields a Completion with empty text rather than
        sinking the batch — with twenty prompts in flight you want the
        nineteen that worked."""
        if not prompts:
            return []
        workers = max_workers or min(len(prompts), self.config.max_completion_workers)

        def one(p: str) -> Completion:
            try:
                return self.complete(p, **kwargs)
            except Exception as e:
                logger.warning(f"complete_many: {str(e)[:120]}")
                return Completion(text="", model="", usage=Usage())

        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(private.in_context(one), prompts))

    def _record(self, done: Completion, operation: str) -> None:
        if self.config.ledger_enabled:
            ledger.record(
                done.model, done.usage.prompt_tokens, done.usage.completion_tokens,
                done.usage.cost_usd, operation=operation, cached=done.cached,
                latency_s=done.latency_s, who=self.caller,
            )

    # ── tools ─────────────────────────────────────────────────────────────

    def search(self, query: str, max_results: int = 5, news: bool = False,
               exclude_domains: Iterable[str] = ()) -> list[SearchResult]:
        """`exclude_domains` drops those sites and their subdomains. Twice as
        many results are asked for, but fewer than `max_results` can remain."""
        from . import search as search_mod
        out = [d.lower().strip().lstrip(".") for d in exclude_domains if d.strip()]
        found = search_mod.search(query, self.config, news=news,
                                  max_results=max_results * 2 if out else max_results)

        def excluded(url: str) -> bool:
            host = (urlparse(url).hostname or "").lower()
            return any(host == d or host.endswith(f".{d}") for d in out)

        return [r for r in found if not excluded(r.url)][:max_results]

    def read_url(self, url: str, max_chars: int = 20000) -> str:
        from . import search as search_mod
        return search_mod.read_url(url, self.config, max_chars=max_chars)

    def answer(
        self,
        question: str,
        *,
        query: str | None = None,
        model: str | None = None,
        tier: str = "balanced",
        max_sources: int = 4,
        read_pages: int = 3,
        via: str = "local",
    ) -> Answer:
        """Answer a question from live sources, with citations.

        `via` chooses who does the retrieving:
          "local"      search + read pages ourselves, then answer. Free.
          "openrouter" one call, OpenRouter searches and answers. Costs money
                       (~$4 per 1000 results on top of tokens) but sails past
                       the CAPTCHAs and rate limits that block local search.

        Check `.grounded` before trusting `.text` — False means the sources
        didn't contain the answer and the text says what was missing."""
        private.forbid("answering from the web")
        return answer_mod.answer_question(
            question, self.config, sidecar=self, query=query, model=model,
            tier=tier, max_sources=max_sources, read_pages=read_pages, via=via,
        )

    def embed(self, texts: list[str] | str, model: str | None = None,
              allow_chat_model: bool = False) -> Embedding:
        """Vectors for text, from a purpose-built embedding model when one is
        available. Check `.dedicated` — False means it fell back to a chat
        model and the vectors are weaker."""
        from . import embed as embed_mod
        return embed_mod.embed([texts] if isinstance(texts, str) else texts,
                               self.config, model=model, allow_chat_model=allow_chat_model)

    def embed_batch(self, texts: list[str], model: str | None = None,
                    task: str = "symmetric") -> Embedding:
        """embed() with explicit task control, for the HTTP layer."""
        from . import embed as embed_mod
        return embed_mod.embed(texts, self.config, model=model, task=task)

    def similarity(self, a: str, b: str, model: str | None = None) -> float:
        """Cosine similarity between two texts, -1 to 1."""
        from . import embed as embed_mod
        r = self.embed([a, b], model=model)
        return embed_mod.cosine(r.vectors[0], r.vectors[1])

    def rank(self, query: str, candidates: list[str], model: str | None = None,
             top_k: int | None = None) -> list[dict]:
        """Candidates ordered by similarity to the query, best first."""
        from . import embed as embed_mod
        return embed_mod.rank(query, candidates, self.config, model=model, top_k=top_k)

    def verify(self, claims: list[str], model: str | None = None) -> list[ClaimVerdict]:
        private.forbid("checking claims against the web")
        return verify_mod.verify_claims(claims, self.config, model=model, sidecar=self)

    def extract_claims(self, text: str, model: str | None = None) -> list[str]:
        return verify_mod.extract_claims(text, self, model=model)

    def fact_check(self, text: str, model: str | None = None) -> list[ClaimVerdict]:
        """Extract the claims from a document and verify each one."""
        return self.verify(self.extract_claims(text, model=model), model=model)

    # ── structured operations ─────────────────────────────────────────────

    def summarise(self, text: str, style: str = "brief", focus: str = "",
                  model: str | None = None) -> str:
        return ops.summarise(self, text, style=style, focus=focus, model=model)

    # Same function, for anyone who spells it the other way.
    summarize = summarise

    def classify(self, items: list[str], labels: list[str], multi: bool = False,
                 model: str | None = None) -> list[dict]:
        return ops.classify(self, items, labels, multi=multi, model=model)

    def extract(self, text: str, fields: dict[str, str], model: str | None = None) -> dict:
        return ops.extract(self, text, fields, model=model)

    # ── introspection ─────────────────────────────────────────────────────

    def models(self, refresh: bool = False) -> list[ModelInfo]:
        """Every model we could route to — cloud catalogue, local Ollama,
        the local servers, the chosen models only the second Mac has, and the
        claude/ aliases when that provider is on."""
        from . import choose
        here = local.models(self.config)
        return (
            catalogue.openrouter_models(self.config, force_refresh=refresh)
            + catalogue.ollama_models(self.config)
            + here
            + choose.only_there(self.config, here)
            + claude_cli.models(self.config)
            + claude_api.models(self.config)
        )

    def claude_cli_check(self) -> dict:
        """Whether the claude/ provider is installed, enabled and signed in.

        Makes one minimal call when enabled, because nothing cheaper
        distinguishes a live login from an expired one."""
        return claude_cli.check(self.config)

    def allowances(self, refresh: bool = False) -> dict:
        """What every provider has left: OpenRouter credit and free requests,
        the Claude subscription's usage windows, API credit against its
        allowance. See accounts.py for where each number comes from."""
        from . import accounts
        return accounts.report(self.config, refresh=refresh)

    def local_models(self, context_tokens: int = 8000) -> list[dict]:
        """Installed local models (Ollama, and local servers) scored against
        this machine's memory."""
        return hardware.advise(self.config, context_tokens)

    def usage(self, days: int | None = None) -> dict:
        """Spend and call counts from the ledger."""
        return ledger.summary(days)

    def status(self) -> dict:
        """Everything a caller might want to know about this sidecar."""
        from .search import resolve_provider

        try:
            provider = resolve_provider(self.config).__name__.rsplit(".", 1)[-1]
        except Exception as e:
            provider = f"unavailable ({e})"

        installed = self.local_models()
        return {
            "version": __version__,
            "cloud_configured": self.config.has_cloud,
            "key_preview": config_mod.mask_key(self.config.openrouter_api_key),
            "key_source": config_mod.key_source(self.config),
            "default_tier": self.config.default_tier,
            "default_budget": self.config.default_budget,
            "search_provider": provider,
            # Installed-and-enabled only. Auth needs a real call, so status()
            # stays free of one and claude_cli_check() does it on request.
            "claude_cli": {
                "enabled": self.config.claude_cli_enabled,
                "installed": claude_cli.binary(self.config) is not None,
                "models": [m.id for m in claude_cli.models(self.config)],
            },
            "claude_api": {
                **claude_api.check(self.config),
                "models": [m.id for m in claude_api.models(self.config)],
            },
            "hardware": hardware.probe(),
            "local_models": [
                {"id": m["id"], "verdict": m["verdict"], "size_gib": m["size_gib"]}
                for m in installed
            ],
            "local_servers": local.status(self.config),
            "second_mac": macs.brief(self.config),
            "resolved_tiers": self.resolved,
            # Explicit pins, as distinct from what auto-resolution landed on.
            "pinned_tiers": dict(self.config.models),
            "cache": cache.stats(),
            "usage_30d": ledger.summary(30),
        }
