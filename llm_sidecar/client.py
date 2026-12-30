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
import re
import sys
import time
from typing import AsyncIterator, Iterable

import httpx

from . import cluster, local, macs, private, split
from .config import Config
from .types import Completion, SidecarError, Usage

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

    def __init__(self, message: str, status: int | None = 0):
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

# What a message keeps on its way to a provider. Everything an agent's
# conversation needs: the assistant's tool calls, and the results sent back.
MESSAGE_KEYS = ("role", "content", "name", "tool_calls", "tool_call_id")

# Request fields passed to the provider as given. A list and not "whatever
# arrived": `user`, `metadata` and `store` identify the caller and have no
# business leaving the machine, and a strict local server answers 400 to a
# field it has never heard of.
REQUEST_FIELDS = (
    "tools", "tool_choice", "parallel_tool_calls",
    "stop", "seed", "top_p", "top_k", "min_p",
    "presence_penalty", "frequency_penalty", "repetition_penalty",
    "logprobs", "top_logprobs", "logit_bias",
    "reasoning_effort", "enable_thinking", "chat_template_kwargs",
)


def request_extras(fields: dict | None) -> dict:
    """The fields of an incoming request that go to the provider untouched."""
    return {k: v for k, v in (fields or {}).items() if k in REQUEST_FIELDS and v is not None}


def _text_only(model: str, messages: Messages, extra: dict | None) -> None:
    """claude/ and claude-api/ are sent a transcript, and it holds text."""
    if (extra or {}).get("tools") or any(
            m.get("tool_calls") or m.get("role") == "tool" or not isinstance(m.get("content"), str)
            for m in messages):
        raise SidecarError(
            f"{model} cannot be given tools or images through llm-sidecar: Claude is reached "
            "as plain text here. Use a local or OpenRouter model for an agent.")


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
    for m in messages or ():
        row = {k: m[k] for k in MESSAGE_KEYS if m.get(k) is not None}
        if "content" not in row:
            # An assistant turn that only calls tools has null content, and
            # that is how it must go back; anything else gets an empty string.
            row["content"] = None if row.get("tool_calls") else ""
        out.append(row)
    if prompt is not None:
        out.append({"role": "user", "content": prompt})
    if not out:
        raise ValueError("Nothing to send: provide `prompt` or `messages`.")
    return out


def _no_think(model: str, config: Config, extra: dict | None = None,
              place: macs.Place | None = None) -> dict:
    """Payload fields asking a local thinking model to answer directly.
    None when the caller has said what it wants: its word is the later one."""
    if extra and any(k in extra for k in local.NO_THINK):
        return {}
    if local.is_server_model(model):
        return macs.no_think_fields(model, config, place)
    if model.startswith(OLLAMA_PREFIX) and not config.ollama_thinking:
        return {"reasoning_effort": "none"}
    return {}


def _plain(extra: dict | None) -> dict | None:
    """`extra` for the retry after a strict server refused the no-think
    fields: the caller's own copies of them have to go too, or the retry is
    refused for the same reason and retried for ever."""
    if not extra:
        return extra
    return {k: v for k, v in extra.items() if k not in local.NO_THINK}


# oMLX sends the reason it gave up as text of the reply, and then again as an
# error. Passed on, the first would make a refusal look like a reply cut short.
_ERROR_AS_TEXT = re.compile(r"\s*\[Error: .*\]\s*\Z", re.S)


def _raise_for_body(data: dict, model: str) -> None:
    """Catch provider failures that arrive dressed as success."""
    err = data.get("error")
    if err:
        message = err.get("message") if isinstance(err, dict) else str(err)
        status = err.get("code") if isinstance(err, dict) else 0
        raise UpstreamError(f"{model}: {message}", status=status if isinstance(status, int) else 0)
    if not data.get("choices"):
        raise UpstreamError(f"{model}: response contained no choices")
    first = data["choices"][0] if isinstance(data["choices"], list) else None
    if not isinstance(first, dict) or not isinstance(first.get("message"), dict):
        raise UpstreamError(f"{model}: response contained no message")


def _usage_from(raw: dict, is_local: bool) -> Usage:
    # Local inference has no bill, whatever the response claims.
    return Usage(
        prompt_tokens=raw.get("prompt_tokens", 0),
        completion_tokens=raw.get("completion_tokens", 0),
        total_tokens=raw.get("total_tokens", 0),
        cost_usd=0.0 if is_local else (raw.get("cost") or 0.0),
    )


def _shares_with_exo(model: str, config: Config, at: macs.Place | None, inner: bool) -> bool:
    """Whether this request competes with EXO for memory, or is for it: the
    outermost call for a local server's model where EXO is set up."""
    return (at is None and not inner and local.is_server_model(model)
            and cluster.server(config) is not None)


# oMLX reads how much memory is free about once a second.
IMAGES_SETTLE_S = 3.0


def _idle_image_model(model: str, config: Config, at: macs.Place | None, inner: bool):
    """The image engine holding a model this request may ask to give way, or
    None. Only the outermost call, only a model on this machine."""
    if not config.images_yield or at is not None or inner or not local.is_server_model(model):
        return None
    engine = sys.modules.get("llm_sidecar.images.engine")   # not imported: nothing held
    if engine is None or engine.RESIDENT.model is None:
        return None
    server = local.server(config, local.split(model)[0])
    return engine.RESIDENT if server is not None and server.on_this_machine else None


def _image_model_can_go(model: str, config: Config) -> bool:
    """An idle image model is still to give way. That comes before a split:
    the model then runs whole, at full speed."""
    held = _idle_image_model(model, config, None, False)
    return held is not None and not held.in_use


def _out_of_memory(error: Exception) -> bool:
    return getattr(error, "status", None) == 507 or macs._memory(error)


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
    extra: dict | None = None,
    _placed: bool = False,
    _bare: bool = False,
    _at: macs.Place | None = None,
    _shared: bool = False,
    _yielding: bool = False,
) -> Completion:
    """One blocking completion, retrying transient throttling with backoff.

    `extra` is request fields for the provider as they are (see
    REQUEST_FIELDS): tools, stop sequences, sampling.

    `web=True` asks OpenRouter to search and answer in one call. Ignored for
    Ollama, which has no such facility — silently, because the sensible
    fallback for a local model is simply to answer without it, and raising
    would make `web=True` unusable as a default."""
    private.check_model(model, config)
    private.check_messages(messages)
    if model.startswith((CLAUDE_PREFIX, CLAUDE_API_PREFIX)):
        _text_only(model, messages, extra)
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

    held = _idle_image_model(model, config, _at, _yielding or _shared or _placed or _bare)
    if held is not None:
        def again() -> Completion:
            return complete(messages, model, config, max_tokens=max_tokens, temperature=temperature,
                            web=web, web_results=web_results, retry_on_throttle=retry_on_throttle,
                            response_format=response_format, extra=extra, _yielding=True)
        try:
            return again()
        except Exception as e:
            if not _out_of_memory(e) or not held.release_idle():
                raise
            logger.info("the image model gave way to %s", model)
        time.sleep(IMAGES_SETTLE_S)
        return again()

    if _shares_with_exo(model, config, _at, _shared or _placed or _bare):
        def ask() -> Completion:
            return complete(messages, model, config, max_tokens=max_tokens, temperature=temperature,
                            web=web, web_results=web_results, retry_on_throttle=retry_on_throttle,
                            response_format=response_format, extra=extra, _shared=True)
        try:
            return ask()
        except Exception as e:
            if isinstance(e, httpx.ConnectError) and (known := cluster.down(model, config)):
                raise known from e
            if not cluster.freed_for(e, model, config):
                raise
        return ask()

    if _at is None:
        place = macs.first(model, config, split.tokens(messages, max_tokens, extra))
        if place is not None:
            return _complete_on_a_mac(
                place, messages, model, config, retry_on_throttle, max_tokens=max_tokens,
                temperature=temperature, web=web, web_results=web_results,
                response_format=response_format, extra=extra)

    url, wire_model, headers = _at.route if _at else _route(model, config)
    if _at and _at.split:
        extra = split.in_its_words(extra)
    send = macs.post if _at and _at.remote else httpx.post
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
    # `_bare` is the retry after a refusal: the same call without them.
    if not _bare:
        payload.update(_no_think(model, config, extra, _at))
    payload.update(extra or {})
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
            r = local.after_unload(model, lambda: send(url, json=payload, headers=headers,
                                                 timeout=config.request_timeout))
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
                    "raise max_tokens", status=None)    # the same on any Mac
            if _at and _at.split and _half_gone(data.get("usage")):
                raise UpstreamError(f"{model}: {_HALF_GONE}", status=502)
            if _bare:
                local.remember_plain(model)
            return Completion(
                text=text,
                model=model,
                usage=_usage_from(data.get("usage") or {}, is_local),
                latency_s=round(time.time() - started, 3),
                citations=_citations_from(message),
                tool_calls=message.get("tool_calls") or [],
                finish_reason=choice.get("finish_reason") or "stop",
                reasoning=message.get("reasoning_content") or message.get("reasoning") or "",
                served_by=_at.who if _at else "",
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
            if local.is_server_model(model) and not _placed and local.needs_instance(response):
                # EXO runs a model only once it has been asked to start it.
                local.place(model, config)
                return complete(messages, model, config, max_tokens=max_tokens,
                                temperature=temperature, web=web, web_results=web_results,
                                retry_on_throttle=retry_on_throttle,
                                response_format=response_format, extra=extra, _placed=True,
                                _bare=_bare, _at=_at)
            if (local.is_server_model(model) and not macs._memory(e)
                    and local.refused_extras(model, payload, status)):
                # Perhaps a strict server rejecting the no-think fields.
                # Once more without them.
                return complete(messages, model, config, max_tokens=max_tokens,
                                temperature=temperature, web=web, web_results=web_results,
                                retry_on_throttle=retry_on_throttle,
                                response_format=response_format, extra=_plain(extra),
                                _placed=_placed, _bare=True, _at=_at)
            raise
    raise AssertionError("unreachable")  # loop always returns or raises


def _complete_on_a_mac(place: macs.Place, messages: Messages, model: str, config: Config,
                       retry_on_throttle: bool, **kwargs) -> Completion:
    """complete(), with a second Mac to choose from and to fall back on."""
    def run(at: macs.Place, retry: bool) -> Completion:
        if at.why:
            logger.info(f"{model} → {at.label}: {at.why}")
        def ask() -> Completion:
            with macs.in_use(at):
                return complete(messages, model, config, retry_on_throttle=retry, _at=at, **kwargs)

        try:
            return ask()
        except Exception as e:
            if not at.split and macs.stop_split(model, config, e):
                logger.info("an idle split gave way to %s", model)
            elif macs.drop_loaded(at, e):
                logger.info("loading %s again on %s: no room for the prompt", model, at.label)
            else:
                raise
        time.sleep(IMAGES_SETTLE_S)
        return ask()

    def shared(error: Exception) -> macs.Place | None:
        """Both Macs holding the model between them, when that was memory."""
        if _image_model_can_go(model, config):
            return None
        return macs.in_shares(model, config, error, split.tokens(
            messages, kwargs.get("max_tokens", 0), kwargs.get("extra")))

    try:
        # No backoff on the first try: the other Mac is a better use of the
        # wait than asking a full one again.
        return run(place, False)
    except Exception as e:
        if not macs.should_move(e, place):
            raise
        failed = e
    other = macs.other(model, config, place)
    if other is None:
        if retry_on_throttle and isinstance(failed, httpx.HTTPStatusError) \
                and failed.response.status_code in RETRYABLE_STATUS:
            return run(place, True)
        both = shared(failed)
        if both is None:
            raise macs.explain(failed, model, config, place) from failed
        try:
            return run(both, True)
        except Exception as e:
            raise macs.explain(failed, model, config, place) from e
    try:
        return run(other, retry_on_throttle)
    except Exception as e:
        if not macs.should_move(e, other):
            raise
        both = shared(e) or shared(failed)
        if both is None:
            raise macs.explain(failed, model, config, place, then=e) from e
        second = e
    try:
        return run(both, True)
    except Exception as e:
        raise macs.explain(failed, model, config, place, then=second) from e


_HALF_GONE = "the other Mac's half stopped before the reply was finished. Ask again"


def _half_gone(usage: dict | None) -> bool:
    """oMLX ends a reply with "stop" when the other half of a split dies. The
    length of the prompt comes with a real ending only, and is 0 without."""
    return isinstance(usage, dict) and usage.get("prompt_tokens") == 0


async def stream(
    messages: Messages,
    model: str,
    config: Config,
    max_tokens: int = 1000,
    temperature: float = 0.7,
    client: httpx.AsyncClient | None = None,
    response_format: dict | None = None,
    extra: dict | None = None,
    _placed: bool = False,
    _bare: bool = False,
    _at: macs.Place | None = None,
    _shared: bool = False,
    _yielding: bool = False,
) -> AsyncIterator[dict]:
    """Yield {"type": "token", "text": ...} then a final {"type": "usage", ...}.

    Between them, when the model produces them: {"type": "reasoning", "text"},
    {"type": "tool_calls", "delta": [...]} (the provider's own fragments,
    which the consumer joins by index) and {"type": "finish", "reason"}.

    Retries only before the first token — once tokens are out the door the
    consumer has already seen them, and a retry would duplicate the prefix."""
    private.check_model(model, config)
    private.check_messages(messages)
    if model.startswith((CLAUDE_PREFIX, CLAUDE_API_PREFIX)):
        _text_only(model, messages, extra)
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

    held = _idle_image_model(model, config, _at, _yielding or _shared or _placed or _bare)
    if held is not None:
        for last in (False, True):
            started = False
            try:
                async for event in stream(messages, model, config, max_tokens=max_tokens,
                                          temperature=temperature, client=client,
                                          response_format=response_format, extra=extra, _yielding=True):
                    started = True
                    yield event
                return
            except Exception as e:
                if started or last or not _out_of_memory(e) or not held.release_idle():
                    raise
                logger.info("the image model gave way to %s", model)
            await asyncio.sleep(IMAGES_SETTLE_S)

    if _shares_with_exo(model, config, _at, _shared or _placed or _bare):
        for last in (False, True):
            started = False
            try:
                async for event in stream(messages, model, config, max_tokens=max_tokens,
                                          temperature=temperature, client=client,
                                          response_format=response_format, extra=extra, _shared=True):
                    started = True
                    yield event
                return
            except Exception as e:
                if isinstance(e, httpx.ConnectError) and not started:
                    known = await asyncio.to_thread(cluster.down, model, config)
                    if known:
                        raise known from e
                if started or last or not await asyncio.to_thread(cluster.freed_for, e, model, config):
                    raise

    if _at is None:
        # Off the event loop: it asks both servers what they are doing.
        place = await asyncio.to_thread(macs.first, model, config,
                                        split.tokens(messages, max_tokens, extra))
        if place is not None:
            async for event in _stream_on_a_mac(
                    place, messages, model, config, max_tokens=max_tokens,
                    temperature=temperature, client=client,
                    response_format=response_format, extra=extra):
                yield event
            return

    url, wire_model, headers = _at.route if _at else _route(model, config)
    if _at and _at.split:
        extra = split.in_its_words(extra)
    is_local = local.is_local(model)
    payload = {
        "model": wire_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        **({} if _bare else _no_think(model, config, extra, _at)),
        **(extra or {}),
        # OpenRouter only reports usage on a streamed response if asked.
        "stream_options": {"include_usage": True},
    }
    if response_format:
        payload["response_format"] = response_format

    if _at and _at.remote:
        # Its own client, which notices a pulled cable: see macs.
        client = macs.async_client(config.request_timeout)
        owns_client = True
    else:
        owns_client = client is None
    client = client or httpx.AsyncClient(timeout=config.request_timeout)
    delays = config.retry_delays
    until = time.time() + local.UNLOAD_WAIT

    try:
        attempt = 0
        while True:
            emitted = ended = anything = gone = False
            # How a split ended is known only from its token count, which can
            # come before or after the word that it finished.
            held: dict | None = {} if _at and _at.split else None
            notice = ""         # see _ERROR_AS_TEXT
            try:
                async with client.stream("POST", url, json=payload, headers=headers) as resp:
                    if resp.status_code >= 400:
                        # The body is the reason, and is not read unless asked.
                        await resp.aread()
                    resp.raise_for_status()
                    if _bare:
                        local.remember_plain(model)
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):    # the space after it is optional
                            continue
                        chunk = line[5:].strip()
                        if not chunk:
                            continue
                        if chunk == "[DONE]":
                            ended = True
                            break
                        try:
                            data = json.loads(chunk)
                        except json.JSONDecodeError:
                            data = None
                        if not isinstance(data, dict):
                            # Skipped, the reply would be missing a piece and look whole.
                            raise UpstreamError(f"{model}: part of the reply could not be read")
                        if data.get("error"):
                            _raise_for_body(data, model)
                        if notice:
                            # No error came with it: it was the reply after all.
                            emitted = True
                            yield {"type": "token", "text": notice}
                            notice = ""

                        choices = data.get("choices") or []
                        if choices:
                            if not isinstance(choices, list) or not isinstance(choices[0], dict):
                                raise UpstreamError(f"{model}: part of the reply could not be read")
                            anything = True
                            delta = choices[0].get("delta") or {}
                            thought = delta.get("reasoning_content") or delta.get("reasoning")
                            if thought:
                                emitted = True
                                yield {"type": "reasoning", "text": thought}
                            if delta.get("content"):
                                if not emitted and local.is_server_model(model) \
                                        and _ERROR_AS_TEXT.match(str(delta["content"])):
                                    notice = delta["content"]
                                else:
                                    emitted = True
                                    yield {"type": "token", "text": delta["content"]}
                            if delta.get("tool_calls"):
                                emitted = True
                                yield {"type": "tool_calls", "delta": delta["tool_calls"]}
                            if choices[0].get("finish_reason"):
                                ended = True
                                finish = {"type": "finish", "reason": choices[0]["finish_reason"]}
                                if held is None:
                                    yield finish
                                else:
                                    held["finish"] = finish
                        if data.get("usage"):
                            usage = {"type": "usage", "usage": _usage_from(data["usage"], is_local)}
                            if held is None:
                                yield usage
                            else:
                                held["usage"] = usage
                                gone = _half_gone(data["usage"])
                if notice:
                    emitted = True
                    yield {"type": "token", "text": notice}
                if not ended:
                    # Or half an answer would pass for a whole one.
                    raise UpstreamError(f"{model}: the reply stopped before it was finished")
                if not anything:
                    raise UpstreamError(f"{model}: the reply was empty")
                if gone:
                    raise UpstreamError(f"{model}: {_HALF_GONE}")
                for kind in ("finish", "usage"):
                    if held and kind in held:
                        yield held[kind]
                return
            except httpx.HTTPStatusError as e:
                status = e.response.status_code if e.response is not None else 0
                if status in RETRYABLE_STATUS and attempt < len(delays) and not emitted:
                    wait = _retry_delay(e.response, delays[attempt])
                    logger.warning(f"{model} → HTTP {status}, retrying stream in {wait}s")
                    await asyncio.sleep(wait)
                    attempt += 1
                    continue
                if local.is_server_model(model) and local.unloading(e.response) \
                        and not emitted and time.time() < until:
                    await asyncio.sleep(local.UNLOAD_POLL)
                    continue
                if not emitted and not _placed and local.is_server_model(model) \
                        and local.needs_instance(e.response):
                    # Blocking, and off the event loop: placing an instance
                    # can take a minute.
                    await asyncio.to_thread(local.place, model, config)
                    async for event in stream(messages, model, config, max_tokens=max_tokens,
                                              temperature=temperature, client=client,
                                              response_format=response_format, extra=extra,
                                              _placed=True, _bare=_bare, _at=_at):
                        yield event
                    return
                if not emitted and local.is_server_model(model) \
                        and not macs._memory(e) \
                        and local.refused_extras(model, payload, status):
                    # Perhaps a strict server rejecting the no-think
                    # fields; start over without them.
                    async for event in stream(messages, model, config, max_tokens=max_tokens,
                                              temperature=temperature, client=client,
                                              response_format=response_format,
                                              extra=_plain(extra),
                                              _placed=_placed, _bare=True, _at=_at):
                        yield event
                    return
                raise
    finally:
        if owns_client:
            await client.aclose()


async def _stream_on_a_mac(place: macs.Place, messages: Messages, model: str, config: Config,
                           **kwargs) -> AsyncIterator[dict]:
    """stream(), with a second Mac to choose from and to fall back on.

    Only until the first event: after that the reader has part of an answer
    and a second one would be glued to it."""
    failed: Exception | None = None
    second: Exception | None = None
    tried, last, shared = place, False, False
    reloaded: set[str] = set()      # each Mac once
    while True:
        started = told = False
        if place.why:
            logger.info(f"{model} → {place.label}: {place.why}")
        try:
            with macs.in_use(place):
                async for event in stream(messages, model, config, _at=place, **kwargs):
                    started = True
                    # On both: a server need not count tokens.
                    if event["type"] in ("usage", "finish") and place.who:
                        event, told = {**event, "served_by": place.who}, True
                    yield event
                if place.who and not told:
                    yield {"type": "finish", "reason": "stop", "served_by": place.who}
            return
        except Exception as e:
            if not macs.should_move(e, place):
                raise
            if started:
                if macs._memory(e):
                    raise macs.ran_out(e, model, place) from e
                if place.remote:
                    raise macs.SecondMacError(
                        f"{place.server.name} disconnected before the reply finished. "
                        "Ask again to run it on this Mac.") from e
                raise
            if not place.split and await asyncio.to_thread(macs.stop_split, model, config, e):
                logger.info("an idle split gave way to %s", model)
                await asyncio.sleep(IMAGES_SETTLE_S)
                continue
            if place.server.url not in reloaded and await asyncio.to_thread(macs.drop_loaded, place, e):
                reloaded.add(place.server.url)
                logger.info("loading %s again on %s: no room for the prompt", model, place.label)
                await asyncio.sleep(IMAGES_SETTLE_S)
                continue
            if last:
                second = e
            else:
                failed = e
            error = e
        other = None if last else await asyncio.to_thread(macs.other, model, config, place)
        if other is None and not shared and not _image_model_can_go(model, config):
            # Neither could hold it: the two together, if that is set up.
            need = split.tokens(messages, kwargs.get("max_tokens", 0), kwargs.get("extra"))
            for memory in (error, failed):
                other = await asyncio.to_thread(macs.in_shares, model, config, memory, need)
                if other is not None:
                    shared = True
                    break
        if other is None:
            raise await asyncio.to_thread(
                macs.explain, failed, model, config, tried, second) from error
        place, last = other, True
