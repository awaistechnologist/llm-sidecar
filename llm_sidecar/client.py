"""Inference — the actual model calls.

Ollama, OpenRouter and the local servers in local.py (oMLX, mlx-lm, LM
Studio…) all speak OpenAI-compatible chat completions, so the only
difference is the base URL and the auth header. That symmetry is what
makes "local or cloud, same call" possible without an abstraction layer.

The unit of work is a **message list**, not a prompt string. A single prompt is
just the one-message case, and collapsing a conversation into one string loses
turn boundaries that models are trained to attend to.

Rate limits are handled in two places, on purpose:
  - here, by retrying the same model with backoff (transient throttling)
  - in picker.pick(exclude=...), by rotating to a different model (exhausted)
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import AsyncIterator, Iterable

import httpx

from . import local
from .config import Config
from .types import Completion, Usage

logger = logging.getLogger("llm_sidecar.client")

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OLLAMA_PREFIX = "ollama/"
# The third provider is not HTTP at all — see claude_cli. It is dispatched
# before _route() rather than inside it, because a subprocess has no URL and
# no headers to return.
CLAUDE_PREFIX = "claude/"
# The fourth, the Anthropic API through its SDK — also dispatched early.
CLAUDE_API_PREFIX = "claude-api/"
RETRYABLE_STATUS = (429, 503)


class UpstreamError(RuntimeError):
    """A provider failed inside an otherwise-successful HTTP response.

    OpenRouter proxies many providers, and a provider failure often arrives as
    HTTP 200 with an `error` object and no choices. Checking only the status
    code turned that into an empty completion recorded as a success — the
    caller got "" and no rotation happened, because nothing had raised."""

    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status

# OpenRouter can retrieve and answer in a single call via its web plugin.
# This is NOT a search API — you cannot ask it for results without paying for
# a completion too — which is why it lives here rather than in search/.
#
# It is also NOT free: OpenRouter bills roughly $4 per 1000 results on top of
# tokens. Never enabled implicitly; the caller has to ask.
WEB_PLUGIN_ID = "web"
DEFAULT_WEB_RESULTS = 5


def _citations_from(message: dict) -> list[dict]:
    """Pull url_citation annotations out of a response message."""
    out = []
    for note in message.get("annotations") or []:
        if note.get("type") != "url_citation":
            continue
        c = note.get("url_citation") or {}
        if c.get("url"):
            out.append({
                "title": c.get("title", ""),
                "url": c["url"],
                "content": (c.get("content") or "")[:600],
            })
    return out
# Never sleep longer than this on a provider's say-so. Some hand out
# Retry-After values in the hundreds of seconds, which is a hang as far as
# the caller is concerned — better to rotate to another model.
MAX_RETRY_AFTER = 60.0


def _retry_delay(response, fallback: float) -> float:
    """Respect Retry-After when the provider sends one — it knows when the
    window reopens and we're guessing. Clamped, and only when it beats our
    own backoff, so a provider can't shorten a delay we chose deliberately."""
    if response is None:
        return fallback
    raw = response.headers.get("retry-after")
    if not raw:
        return fallback
    try:
        seconds = float(raw)
    except ValueError:
        return fallback   # HTTP-date form; not worth parsing for a retry
    if seconds <= 0:
        return fallback
    return min(max(seconds, fallback), MAX_RETRY_AFTER)

Messages = list[dict]


def _route(model: str, config: Config) -> tuple[str, str, dict]:
    """(url, wire_model, headers) for a model id."""
    if local.is_server_model(model):
        return local.route(model, config)
    if model.startswith(OLLAMA_PREFIX):
        return (
            f"{config.ollama_host}/v1/chat/completions",
            model[len(OLLAMA_PREFIX):],
            {"Content-Type": "application/json"},
        )
    return (
        OPENROUTER_CHAT_URL,
        model,
        {
            "Authorization": f"Bearer {config.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": config.referer,
            "X-Title": config.app_title,
        },
    )


def build_messages(
    prompt: str | None = None,
    system: str | None = None,
    messages: Iterable[dict] | None = None,
) -> Messages:
    """Normalise the three ways a caller can express a request.

    `messages` passes through untouched (the fidelity path). `prompt`/`system`
    is the convenience path. Given both, the prompt is appended as a final
    user turn — that's what a caller continuing a conversation means."""
    out: Messages = []
    if system:
        out.append({"role": "system", "content": system})
    if messages:
        out.extend({"role": m["role"], "content": m.get("content", "")} for m in messages)
    if prompt is not None:
        out.append({"role": "user", "content": prompt})
    if not out:
        raise ValueError("Nothing to send: provide `prompt` or `messages`.")
    return out


def _no_think(model: str, config: Config) -> dict:
    """Payload fields asking a local thinking model to answer directly."""
    if local.is_server_model(model):
        return local.no_think_fields(model, config)
    if model.startswith(OLLAMA_PREFIX) and not config.ollama_thinking:
        return {"reasoning_effort": "none"}
    return {}


def _raise_for_body(data: dict, model: str) -> None:
    """Catch provider failures that arrive dressed as success."""
    err = data.get("error")
    if err:
        message = err.get("message") if isinstance(err, dict) else str(err)
        status = err.get("code") if isinstance(err, dict) else 0
        raise UpstreamError(f"{model}: {message}", status=status if isinstance(status, int) else 0)
    if not data.get("choices"):
        raise UpstreamError(f"{model}: response contained no choices")


def _usage_from(raw: dict, is_local: bool) -> Usage:
    # Local inference has no bill, whatever the response claims.
    return Usage(
        prompt_tokens=raw.get("prompt_tokens", 0),
        completion_tokens=raw.get("completion_tokens", 0),
        total_tokens=raw.get("total_tokens", 0),
        cost_usd=0.0 if is_local else (raw.get("cost") or 0.0),
    )


def complete(
    messages: Messages,
    model: str,
    config: Config,
    max_tokens: int = 1000,
    temperature: float = 0.7,
    web: bool = False,
    web_results: int = DEFAULT_WEB_RESULTS,
    retry_on_throttle: bool = True,
    response_format: dict | None = None,
) -> Completion:
    """One blocking completion, retrying transient throttling with backoff.

    `web=True` asks OpenRouter to search and answer in one call. Ignored for
    Ollama, which has no such facility — silently, because the sensible
    fallback for a local model is simply to answer without it, and raising
    would make `web=True` unusable as a default."""
    if model.startswith(CLAUDE_PREFIX):
        from . import claude_cli
        if web:
            # Same reasoning as Ollama: log, don't raise. The CLI is run with
            # --tools "" and so has no WebFetch to offer.
            logger.info(f"web=True ignored for {model} (no retrieval via claude -p)")
        return claude_cli.complete(
            messages, model, config, max_tokens=max_tokens,
            temperature=temperature, response_format=response_format,
        )

    if model.startswith(CLAUDE_API_PREFIX):
        from . import claude_api
        if web:
            logger.info(f"web=True ignored for {model} (no retrieval via claude-api/)")
        return claude_api.complete(
            messages, model, config, max_tokens=max_tokens,
            response_format=response_format,
        )

    url, wire_model, headers = _route(model, config)
    is_local = local.is_local(model)
    payload = {
        "model": wire_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format:
        # Routed through rather than invented: Ollama's OpenAI-compatible shim
        # and OpenRouter both accept response_format, including a full
        # json_schema, and enforce it at decode time. That is strictly better
        # than asking a model nicely and parsing whatever comes back.
        payload["response_format"] = response_format
    payload.update(_no_think(model, config))
    if web and not is_local:
        payload["plugins"] = [{"id": WEB_PLUGIN_ID, "max_results": web_results}]
    elif web and is_local:
        logger.info(f"web=True ignored for local model {model}")

    # When the caller can rotate to a different verified model, waiting out a
    # throttle is the wrong trade: 25s of backoff to reuse a rate-limited
    # endpoint, versus one probe to reach a working one.
    delays = config.retry_delays if retry_on_throttle else ()
    started = time.time()
    for attempt in range(len(delays) + 1):
        try:
            r = httpx.post(url, json=payload, headers=headers, timeout=config.request_timeout)
            r.raise_for_status()
            data = r.json()
            _raise_for_body(data, model)
            choice = (data.get("choices") or [{}])[0]
            message = choice.get("message", {}) or {}
            text = message.get("content") or ""
            if not text and (message.get("reasoning") or message.get("reasoning_content")) \
                    and choice.get("finish_reason") == "length":
                # A thinking model that spent the whole budget reasoning. An
                # error rather than "" (or the literal None it used to come
                # back as), so an auto-picked request moves to another model.
                raise UpstreamError(
                    f"{model}: used all {max_tokens} tokens thinking and gave no answer; "
                    "raise max_tokens", status=0)
            return Completion(
                text=text,
                model=model,
                usage=_usage_from(data.get("usage") or {}, is_local),
                latency_s=round(time.time() - started, 3),
                citations=_citations_from(message),
            )
        except (httpx.HTTPStatusError, UpstreamError) as e:
            if isinstance(e, UpstreamError):
                status, response = e.status, None
            else:
                status = e.response.status_code if e.response is not None else 0
                response = e.response
            if status in RETRYABLE_STATUS and attempt < len(delays):
                wait = _retry_delay(response, delays[attempt])
                logger.warning(f"{model} → {status}, retrying in {wait}s")
                time.sleep(wait)
                continue
            if local.is_server_model(model) and local.refused_extras(model, payload, status):
                # A strict server rejected the no-think fields. Once more
                # without them; it is remembered for later calls.
                return complete(messages, model, config, max_tokens=max_tokens,
                                temperature=temperature, web=web, web_results=web_results,
                                retry_on_throttle=retry_on_throttle,
                                response_format=response_format)
            raise
    raise AssertionError("unreachable")  # loop always returns or raises


async def stream(
    messages: Messages,
    model: str,
    config: Config,
    max_tokens: int = 1000,
    temperature: float = 0.7,
    client: httpx.AsyncClient | None = None,
) -> AsyncIterator[dict]:
    """Yield {"type": "token", "text": ...} then a final {"type": "usage", ...}.

    Retries only before the first token — once tokens are out the door the
    consumer has already seen them, and a retry would duplicate the prefix."""
    if model.startswith(CLAUDE_PREFIX):
        from . import claude_cli
        async for event in claude_cli.stream(
            messages, model, config, max_tokens=max_tokens, temperature=temperature,
        ):
            yield event
        return
    if model.startswith(CLAUDE_API_PREFIX):
        from . import claude_api
        async for event in claude_api.stream(messages, model, config, max_tokens=max_tokens):
            yield event
        return

    url, wire_model, headers = _route(model, config)
    is_local = local.is_local(model)
    payload = {
        "model": wire_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        **_no_think(model, config),
        # OpenRouter only reports usage on a streamed response if asked.
        "stream_options": {"include_usage": True},
    }

    owns_client = client is None
    client = client or httpx.AsyncClient(timeout=config.request_timeout)
    delays = config.retry_delays

    try:
        for attempt in range(len(delays) + 1):
            emitted = False
            try:
                async with client.stream("POST", url, json=payload, headers=headers) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        chunk = line[6:].strip()
                        if chunk == "[DONE]":
                            break
                        try:
                            data = json.loads(chunk)
                        except json.JSONDecodeError:
                            continue

                        choices = data.get("choices") or []
                        if choices:
                            delta = (choices[0].get("delta") or {}).get("content")
                            if delta:
                                emitted = True
                                yield {"type": "token", "text": delta}
                        if data.get("usage"):
                            yield {
                                "type": "usage",
                                "usage": _usage_from(data["usage"], is_local),
                            }
                return
            except httpx.HTTPStatusError as e:
                status = e.response.status_code if e.response is not None else 0
                if status in RETRYABLE_STATUS and attempt < len(delays) and not emitted:
                    wait = _retry_delay(e.response, delays[attempt])
                    logger.warning(f"{model} → HTTP {status}, retrying stream in {wait}s")
                    await asyncio.sleep(wait)
                    continue
                if not emitted and local.is_server_model(model) \
                        and local.refused_extras(model, payload, status):
                    # A strict server rejected the no-think fields; it is
                    # remembered, so starting over sends without them.
                    async for event in stream(messages, model, config, max_tokens=max_tokens,
                                              temperature=temperature, client=client):
                        yield event
                    return
                raise
    finally:
        if owns_client:
            await client.aclose()
