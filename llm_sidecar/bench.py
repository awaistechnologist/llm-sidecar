"""Measure the models on this machine, and remember what was measured.

The picker has to rank local models without having run them. Until now it
guessed from the file size and from names (`35B-A3B` means 3B active), and
a guess is wrong for any model that does not say so in its name. A run of
`llm-sidecar bench` replaces the guess with numbers from this machine:

  load      seconds until a cold model answers
  first     seconds to the first token once it is loaded
  reads     prompt tokens per second, on a prompt it has not seen
  writes    tokens per second while generating
  checks    whether it answers a question exactly, fills a JSON schema, and
            calls a tool when offered one

`fast` then orders by `writes`, and a request that carries tools skips a
model that failed the tools check. Results are kept with the usage ledger,
not in the cache: clearing the cache should not forget them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import replace
from pathlib import Path

import httpx

from . import client, local, split
from .config import Config

logger = logging.getLogger("llm_sidecar.bench")

OLLAMA_PREFIX = "ollama/"

SPEED_PROMPT = ("Explain in about 250 words how a bicycle stays upright while moving. "
                "Plain prose, no lists.")
SPEED_TOKENS = 320

# Long enough that reading it dominates the time to the first token: about
# 2,000 tokens. An agent's instructions alone are several times that, so a
# model that reads slowly is slow in an agent whatever it writes at.
_PARAGRAPH = ("The harbour ledger for the season records each vessel by its tonnage, its "
              "master, the cargo declared at the customs house and the berth assigned. "
              "Entries are made in ink on arrival and countersigned on departure, and any "
              "correction is initialled in the margin by the clerk on duty that day. ")
READ_PARAGRAPHS = 34
# A reply has to start before the prompt speed can be timed, and one token
# is all that needs.
READ_TOKENS = 4

TOOLS = [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}]
SCHEMA = {"type": "json_schema", "json_schema": {"name": "landmark", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["name", "year"],
    "properties": {"name": {"type": "string"}, "year": {"type": "integer"}}}}}


def _file() -> Path:
    # Looked up on each call: tests and LLM_SIDECAR_DATA both move it.
    from . import ledger
    return ledger.DATA_DIR / "bench.json"


def results() -> dict[str, dict]:
    """Everything measured so far, by model id."""
    try:
        data = json.loads(_file().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save(model: str, row: dict) -> None:
    data = results()
    data[model] = row
    try:
        path = _file()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        logger.debug("could not save benchmark results", exc_info=True)


def speeds() -> dict[str, float]:
    """Measured tokens per second, for the models that have one."""
    return {m: r["tok_s"] for m, r in results().items() if r.get("tok_s")}


def fails_tools(model: str) -> bool:
    """True only when a benchmark offered this model a tool and it did not
    call it. Never measured is not a failure."""
    return (results().get(model, {}).get("checks") or {}).get("tools") is False


# ── one model ────────────────────────────────────────────────────────────


def _is_loaded(model: str, config: Config) -> bool:
    if local.is_server_model(model):
        return model in local.loaded(config)
    if model.startswith(OLLAMA_PREFIX):
        from . import hardware
        return model[len(OLLAMA_PREFIX):] in hardware.loaded_models(config)
    return True     # a cloud model has nothing to load


def _unload(model: str, config: Config) -> None:
    """Put back the memory of a model this run loaded."""
    try:
        if local.is_server_model(model):
            local.unload_one(config, model)
        elif model.startswith(OLLAMA_PREFIX):
            httpx.post(f"{config.ollama_host}/api/generate", timeout=15.0,
                       json={"model": model[len(OLLAMA_PREFIX):], "keep_alive": 0})
    except httpx.HTTPError:
        pass


async def _timed(messages: list[dict], model: str, config: Config, max_tokens: int) -> dict:
    started = time.perf_counter()
    first = last = None
    pieces = 0
    usage = None
    async for ev in client.stream(messages, model, config, max_tokens=max_tokens, temperature=0.0):
        if ev["type"] in ("token", "reasoning", "tool_calls"):
            last = time.perf_counter()
            first = first or last
            pieces += 1
        elif ev["type"] == "usage":
            usage = ev["usage"]
    if first is None:
        raise RuntimeError("the model returned nothing")
    return {
        "first_s": first - started,
        "span_s": last - first,
        # Servers send one piece per token, near enough, and that is the
        # fallback for one that reports no usage on a stream.
        "completion_tokens": (usage.completion_tokens if usage else 0) or pieces,
        "prompt_tokens": usage.prompt_tokens if usage else 0,
    }


def _checks(model: str, config: Config) -> dict[str, bool]:
    def ask(prompt: str, **k):
        return client.complete([{"role": "user", "content": prompt}], model, config,
                               temperature=0.0, retry_on_throttle=False, **k)

    out = {}
    try:
        out["answer"] = "391" in ask("What is 17 * 23? Reply with the number only.",
                                     max_tokens=400).text
    except Exception:
        out["answer"] = False
    try:
        got = json.loads(ask("The Eiffel Tower was completed in 1889. Extract the landmark.",
                             max_tokens=400, response_format=SCHEMA).text)
        out["json"] = got.get("year") == 1889 and "eiffel" in str(got.get("name", "")).lower()
    except Exception:
        out["json"] = False
    try:
        calls = ask("What is the weather in Lahore right now?", max_tokens=400,
                    extra={"tools": TOOLS}).tool_calls
        fn = calls[0]["function"]
        out["tools"] = (fn["name"] == "get_weather"
                        and "lahore" in str(json.loads(fn["arguments"]).get("city", "")).lower())
    except Exception:
        out["tools"] = False
    return out


def run_one(model: str, config: Config, quick: bool = False) -> dict:
    """Benchmark one model and save the result. `quick` measures load and
    writing speed only. Always returns a row; a model that could not be
    run has an `error` in it and nothing is saved."""
    # The numbers describe this Mac, so nothing may run on the second one.
    config = replace(config, second_mac={})
    if local.is_server_model(model):
        srv = local.server(config, local.split(model)[0])
        away = split.leaves_this_mac(srv, local.split(model)[1]) if srv is not None else False
        if away:
            return {"error": "it is split across two Macs, and this measures one"}
        if away is None:
            return {"error": f"{srv.name} did not say whether it runs here or split across two Macs"}
    was_loaded = _is_loaded(model, config)
    row: dict = {"at": int(time.time())}
    try:
        started = time.perf_counter()
        client.complete([{"role": "user", "content": "Reply with OK."}], model, config,
                        max_tokens=512, temperature=0.0, retry_on_throttle=False)
        # Only a cold start says anything about loading.
        row["load_s"] = None if was_loaded else round(time.perf_counter() - started, 1)

        t = asyncio.run(_timed([{"role": "user", "content": SPEED_PROMPT}],
                               model, config, SPEED_TOKENS))
        row["first_s"] = round(t["first_s"], 2)
        if t["completion_tokens"] > 1 and t["span_s"] > 0:
            row["tok_s"] = round((t["completion_tokens"] - 1) / t["span_s"], 1)

        if not quick:
            # A new first line each run: a server that caches prompt prefixes
            # would otherwise answer the second run without reading.
            text = f"Ledger {uuid.uuid4().hex}.\n" + _PARAGRAPH * READ_PARAGRAPHS
            t = asyncio.run(_timed(
                [{"role": "user", "content": text + "\nHow many vessels are named? One word."}],
                model, config, READ_TOKENS))
            if t["prompt_tokens"] and t["first_s"] > 0:
                row["prompt_tok_s"] = round(t["prompt_tokens"] / t["first_s"])
            row["checks"] = _checks(model, config)
    except Exception as e:
        detail = ""
        response = getattr(e, "response", None)
        if response is not None:
            try:
                body = response.json()
                detail = body.get("detail") or (body.get("error") or {}).get("message") or ""
            except (ValueError, AttributeError):
                pass
        return {"error": (str(detail) or f"{type(e).__name__}: {e}")[:240]}
    finally:
        if not was_loaded:
            _unload(model, config)

    if quick:
        # Keep what a full run measured earlier and this one did not.
        row = {**{k: v for k, v in results().get(model, {}).items()
                  if k in ("prompt_tok_s", "checks")}, **row}
    save(model, row)
    return row


def targets(config: Config, names: list[str] | None = None, everything: bool = False) -> list[str]:
    """What to benchmark: the ids given, or every local chat model that
    fits this machine. `everything` adds the ones that may not."""
    if names:
        return list(names)
    from . import catalogue, hardware
    return [r["id"] for r in hardware.advise(config)
            if not catalogue.is_specialised(r["id"]) and not r["id"].endswith(split.SUFFIX)
            and (everything or r["verdict"] in ("fits", "tight"))]
