"""Model picker — hand back a model that is verifiably working *right now*.

This is the piece that makes free tiers usable. A catalogue entry tells you a
model exists; it doesn't tell you the provider hasn't throttled you, retired
the checkpoint, or started returning empty completions. So before returning a
model we spend one tiny call ("Reply with OK") proving it answers.

`pick_pool` extends that to a set of distinct working models mapped onto
fast/balanced/powerful, so a caller running several requests in parallel
spreads them across providers instead of stampeding one free endpoint.

Ported from Agora's backend/services/model_picker.py, with the SQLAlchemy
session dependency removed.
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor

import httpx

from . import catalogue, local, macs, private
from .config import Config
from .types import ModelInfo, NoWorkingModel, Pick, SidecarError

logger = logging.getLogger("llm_sidecar.picker")

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OLLAMA_PREFIX = "ollama/"
BUDGETS = ("free", "cheap", "best")

# Candidates are probed in waves rather than one at a time. Sequential walking
# meant a cold start paid the full timeout for every dead model in front of
# the live one — with a 15s timeout and four stale entries, over a minute
# before the first token. A wave costs a few extra tiny calls (free models,
# a few hundred tokens at most) in exchange for bounding that to one timeout.
PROBE_WAVE = 3

# A local server may have to read tens of GB from disk before it can say OK.
# Ollama's 30 s predates models this size; a server that is simply down
# refuses the connection at once, so the wait is only paid for a real load.
LOCAL_SERVER_PRETEST_TIMEOUT = 90.0

# Room for a reasoning model to think and still write "OK". Non-reasoning
# models stop after one token, so the cap only costs anything when needed.
PRETEST_MAX_TOKENS = 512

# Preference is expressed as model *families*, not exact ids.
#
# An earlier version listed exact ids and rotted fast: of nine curated free
# picks, one still existed a few months later — every version bump
# (claude-haiku-4-5 -> 4-6, gemma-3 -> gemma-4) silently dropped an entry, and
# the "curated" list quietly stopped curating anything.
#
# A family survives those bumps. Order is preference, best first; anything
# unmatched still competes on the tie-breaker below, so a good model we have
# never heard of is ranked, not excluded.
PREFERRED_FAMILIES = {
    # Free: the open-weight families that reason well enough for real work.
    "free": (
        "deepseek", "qwen", "llama", "gemma", "mistral", "nemotron",
        "glm", "hermes", "command", "phi", "olmo",
    ),
    # Cheap: every vendor's small/fast line, whatever they call it this year.
    "cheap": (
        "haiku", "flash", "mini", "nano", "small", "lite", "turbo",
        "gemma", "llama", "qwen",
    ),
    # Best: the frontier lines.
    "best": (
        "opus", "sonnet", "gpt-5", "gpt-4", "pro", "ultra", "grok",
        "deepseek-r", "large",
    ),
}


def family_rank(model_id: str, budget: str) -> int:
    """Index of the first matching family, or a value past the end.

    Lower is better. Unmatched models are not excluded — they sort after the
    known families and then compete on price or context like everyone else."""
    lower = model_id.lower()
    families = PREFERRED_FAMILIES.get(budget, ())
    for i, family in enumerate(families):
        if family in lower:
            return i
    return len(families)


def _matches_budget(m: ModelInfo, budget: str) -> bool:
    p = m.prompt_price_per_million
    if budget == "free":
        return m.is_free
    if budget == "cheap":
        return (not m.is_free) and 0 < p <= 1.0
    if budget == "best":
        return p >= 5.0
    return False


def _local_for_tier(models: list, tier: str | None) -> list[str]:
    """Order local models to match what the tier word actually promises.

    Without this, every tier took the largest installed model — so "fast" on a
    laptop meant a 19 GB 32B, the slowest thing available. The label said the
    opposite of what it did.

    balanced and powerful both take the biggest that fits, deliberately: RAM,
    not preference, is the ceiling locally, and pretending otherwise would
    just mean two names for one model."""
    by_size = sorted(models, key=lambda m: m.size_bytes)
    if tier == "fast":
        # Smallest first — the point of the tier is latency. Anything tiny
        # enough to be useless is still better here than a 30-second load.
        return [m.id for m in sorted(models, key=_slowness(models))]
    return [m.id for m in reversed(by_size)]


def _slowness(models: list):
    """A sort key for `fast`: seconds per token, measured where
    `llm-sidecar bench` has run and estimated for the rest.

    With nothing measured it is the work per token, as before. With some
    measured, the others are placed among them by scaling their work per
    token with what the measured ones show this machine does with it, so a
    model does not win or lose the tier for not having been benchmarked."""
    from . import bench
    measured = {m.id: s for m in models if (s := bench.speeds().get(m.id))}
    if not measured:
        return _work_per_token
    by_id = {m.id: m for m in models}
    rates = sorted(s * _work_per_token(by_id[i]) for i, s in measured.items()
                   if _work_per_token(by_id[i]))
    per_second = rates[len(rates) // 2] if rates else 0.0

    def key(m: ModelInfo) -> float:
        if m.id in measured:
            return 1.0 / measured[m.id]
        return _work_per_token(m) / per_second if per_second else 0.0
    return key


# "A3B" in Qwen3.6-35B-A3B: a mixture-of-experts model that runs 3B of its
# parameters for each token.
_ACTIVE = re.compile(r"(?<![A-Za-z0-9])A(\d+(?:\.\d+)?)B(?![A-Za-z])")


def _work_per_token(m: ModelInfo) -> float:
    """What decides a local model's speed, in bytes of weights read per
    token: its size, unless its name says only part of it is active.

    Size alone ranked a 35B model with 3B active behind a dense 27B. Measured
    on an M3 Max the first writes 85 tokens a second and the second 17, so
    "fast" was choosing the model five times slower."""
    active = _ACTIVE.search(m.id)
    if active and m.size_bytes:
        # The same bytes-per-parameter as a 4-bit build; only the order
        # matters, and it has to be comparable with size_bytes.
        return min(float(m.size_bytes), float(active.group(1)) * 1e9 * 0.56)
    return float(m.size_bytes)


def candidates(config: Config, budget: str, tier: str | None = None,
               tools: bool = False) -> list[str]:
    """Ordered candidate model ids for a budget.

    `tools=True` is a request that carries tool definitions: models known
    not to accept them are left out, since they would answer the probe and
    then refuse the real call.

    Sorted by model family first (see PREFERRED_FAMILIES), then by whatever
    matters for that budget — context length when everything is free, price
    when it isn't.

    For `free`, local models (Ollama's, and those on the servers in
    local.py) join the list. Their position depends on
    whether a cloud key exists: with a key, cloud free models go first (they
    are usually stronger than what fits on a laptop) and Ollama is the safety
    net; without one, Ollama is the only thing that can work."""
    cloud = catalogue.openrouter_models(config)
    in_budget = [
        m for m in cloud
        if _matches_budget(m, budget) and not catalogue.is_specialised(m.id)
        and (m.tools or not tools)
    ]

    if budget == "free":
        # Nothing to price-sort on; roomier context breaks the tie.
        in_budget.sort(key=lambda m: (family_rank(m.id, budget), -m.context_length))
    elif budget == "cheap":
        in_budget.sort(key=lambda m: (family_rank(m.id, budget), m.prompt_price_per_million))
    else:
        in_budget.sort(key=lambda m: (family_rank(m.id, budget), -m.prompt_price_per_million))

    cloud_candidates = [m.id for m in in_budget]
    if budget == "free":
        # Today's free-model requests are used up (by the last reading, no
        # fetch): every free cloud model would 429, so go straight to local.
        from . import accounts
        if accounts.openrouter_free_exhausted(config):
            cloud_candidates = []
    if budget != "free":
        return cloud_candidates

    from . import choose
    here = catalogue.ollama_models(config) + local.models(config)
    on_machine = choose.split_last(_local_for_tier(
        choose.preferred(here + choose.only_there(config, here), config), tier), config, tier)
    if tools:
        # A local model is assumed to take tools unless a benchmark offered
        # it one and it did not call it.
        from . import bench
        on_machine = [m for m in on_machine if not bench.fails_tools(m)]
    return cloud_candidates + on_machine if config.has_cloud else on_machine + cloud_candidates


def pretest(model_id: str, config: Config) -> tuple[bool, str | None]:
    """One tiny call proving the model answers. Returns (ok, reason_if_not).

    With a second Mac set up, a model works if either Mac can run it. With
    EXO set up, one that has no room is tried again once EXO has given its
    memory back."""
    from . import cluster
    ok, reason = _pretest_anywhere(model_id, config)
    if not ok and "HTTP 507" in (reason or "") and local.is_server_model(model_id) \
            and not cluster.is_ours(model_id, config) and cluster.give_back(config):
        return _pretest_anywhere(model_id, config)
    return ok, reason


def _pretest_anywhere(model_id: str, config: Config) -> tuple[bool, str | None]:
    if not local.is_server_model(model_id):
        return _pretest(model_id, config)
    try:
        place = macs.first(model_id, config)
    except SidecarError as e:
        return False, str(e)[:200]
    if place is None:
        return _pretest(model_id, config)
    with macs.in_use(place):
        ok, reason = _pretest(model_id, config, place)
    if ok:
        return ok, reason
    other = macs.other(model_id, config, place)
    if other is None:
        return ok, reason
    with macs.in_use(other):
        ok, second = _pretest(model_id, config, other)
    return ok, None if ok else f"{reason}; on the other Mac: {second}"


def _pretest(model_id: str, config: Config,
             place: macs.Place | None = None) -> tuple[bool, str | None]:
    is_ollama = model_id.startswith(OLLAMA_PREFIX)
    extras: dict = {}
    if local.is_server_model(model_id):
        try:
            url, wire_model, headers = place.route if place else local.route(model_id, config)
        except Exception as e:
            return False, str(e)[:120]
        timeout = LOCAL_SERVER_PRETEST_TIMEOUT
        extras = macs.no_think_fields(model_id, config, place)
    elif is_ollama:
        url = f"{config.ollama_host}/v1/chat/completions"
        wire_model = model_id[len(OLLAMA_PREFIX):]
        headers = {"Content-Type": "application/json"}
        # A cold local model has to be loaded into memory on first call.
        timeout = 30.0
        if not config.ollama_thinking:
            # Same as the real calls (client.complete): a local thinking
            # model is asked not to think, so the probe tests what will be
            # used.
            extras = {"reasoning_effort": "none"}
    else:
        if not config.has_cloud:
            return False, "no api key"
        url = OPENROUTER_CHAT_URL
        wire_model = model_id
        headers = {
            "Authorization": f"Bearer {config.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": config.referer,
            "X-Title": config.app_title,
        }
        timeout = config.pretest_timeout

    payload = {
        "model": wire_model,
        "messages": [{"role": "user", "content": "Reply with 'OK' and nothing else."}],
        # Reasoning models spend their allowance thinking before they write
        # any content. With a 10-token cap they return empty content and fail
        # the pretest although they work, which left `free` with no model.
        "max_tokens": PRETEST_MAX_TOKENS,
        "temperature": 0.0,
    }
    payload.update(extras)
    send = macs.post if place and place.remote else httpx.post
    try:
        r = local.after_unload(model_id, lambda: send(url, headers=headers, json=payload, timeout=timeout))
        if local.is_server_model(model_id) and local.needs_instance(r):
            # EXO: start the model, as any other runtime does on a first call.
            local.place(model_id, config)
            r = send(url, headers=headers, json=payload, timeout=timeout)
        if local.is_server_model(model_id) and local.refused_extras(model_id, payload, r.status_code):
            r = send(url, headers=headers, json=payload, timeout=timeout)
            if r.status_code == 200:
                local.remember_plain(model_id)
        if r.status_code != 200:
            if local.is_server_model(model_id):
                # A local server usually says why, and the why is the fix:
                # oMLX answers 507 with "does not fit under the memory
                # ceiling; close other apps".
                try:
                    body = r.json()
                    detail = body.get("detail") or (body.get("error") or {}).get("message") or ""
                except (ValueError, AttributeError):
                    detail = ""
                if detail:
                    return False, f"HTTP {r.status_code}: {str(detail)[:200]}"
            return False, f"HTTP {r.status_code}"
        choices = r.json().get("choices") or []
        if not choices:
            return False, "no choices"
        content = (choices[0].get("message") or {}).get("content") or ""
        if not content.strip():
            return False, "empty content"
        return True, None
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:80]}"


def _waves(cand: list[str]):
    """Candidates grouped for probing: cloud models PROBE_WAVE at a time,
    local models one at a time.

    A probe of a local model makes its runtime load it. Three at once meant
    three models read from disk to answer "OK", and on a machine that holds
    one, each load evicted the last: a 21 GB model was loaded, thrown out
    for a 16 GB one, and loaded again on the next call."""
    wave: list[str] = []
    for c in cand:
        if local.is_local(c):
            if wave:
                yield wave
                wave = []
            yield [c]
            continue
        wave.append(c)
        if len(wave) == PROBE_WAVE:
            yield wave
            wave = []
    if wave:
        yield wave


def pick(
    config: Config,
    budget: str | None = None,
    max_attempts: int = 6,
    exclude: set[str] | None = None,
    tier: str | None = None,
    tools: bool = False,
) -> Pick:
    """Return the first candidate that passes a live pretest.

    `exclude` skips ids already known bad in this run — a model can pass
    pretest and then 429 on the real call, and we shouldn't hand it back again.

    Raises NoWorkingModel if every candidate fails."""
    budget = budget or config.default_budget
    if budget not in BUDGETS:
        raise NoWorkingModel(f"Unknown budget: {budget!r}. Expected one of {BUDGETS}.")

    cand = [c for c in candidates(config, budget, tier, tools=tools)
            if not exclude or c not in exclude]
    if private.model_here():
        cand = [c for c in cand if not private.why_not(c, config)]
        if not cand:
            raise NoWorkingModel(
                "local_only: no model on this machine can take this request. "
                "Install one (llm-sidecar pull) or start the server that has it.")

    # Without a key, cloud candidates can only fail — drop them so we don't
    # burn the attempt allowance discovering that one at a time.
    if not config.has_cloud:
        cand = [c for c in cand if local.is_local(c)]

    if not cand:
        raise NoWorkingModel(
            f"No candidates for budget {budget!r}. "
            + ("Install Ollama, add a local server (llm-sidecar local add), "
               "or set OPENROUTER_API_KEY." if not config.has_cloud
               else "Try a different budget or refresh the catalogue.")
        )

    cand = cand[:max_attempts]
    names = {m.id: m.name for m in catalogue.openrouter_models(config)}
    attempts: list[dict] = []

    def friendly(model_id: str) -> str:
        if model_id.startswith(OLLAMA_PREFIX):
            return f"{model_id[len(OLLAMA_PREFIX):]} (local)"
        if local.is_server_model(model_id):
            name, wire = local.split(model_id)
            return f"{wire} ({name})"
        return names.get(model_id, model_id)

    for wave in _waves(cand):
        with ThreadPoolExecutor(max_workers=len(wave)) as pool:
            results = list(pool.map(private.in_context(lambda m: (m, *pretest(m, config))), wave))

        for model_id, ok, reason in results:
            attempts.append({"id": model_id, "ok": ok, "reason": reason})

        # Priority order within the wave still wins — probing concurrently
        # must not change *which* model gets chosen, only how fast we find it.
        for model_id, ok, _ in results:
            if ok:
                return Pick(model_id=model_id, model_name=friendly(model_id), attempts=attempts)

    raise NoWorkingModel(
        f"Tried {len(attempts)} candidate model(s) for budget {budget!r}; none responded.",
        attempts=attempts,
    )


def pick_pool(
    config: Config,
    budget: str | None = None,
    max_attempts: int = 8,
    exclude: set[str] | None = None,
) -> dict[str, Pick]:
    """Up to three *distinct* working models, mapped to fast/balanced/powerful.

    Spreading parallel work across providers is the difference between a free
    tier that works and one that 429s halfway through. Local runs skip this —
    a single Ollama model has no per-provider quota to spread across, and
    loading three models into memory would be actively worse.

    Falls back to repeating the primary pick for tiers we couldn't fill, so
    the returned dict always has all three keys."""
    first = pick(config, budget, max_attempts=max_attempts, exclude=exclude)

    if local.is_local(first.model_id) or not config.has_cloud:
        return {tier: first for tier in ("fast", "balanced", "powerful")}

    excluded = set(exclude or ()) | {first.model_id}
    extras: list[Pick] = []
    for _ in range(2):
        try:
            nxt = pick(config, budget, max_attempts=max_attempts, exclude=excluded)
        except NoWorkingModel:
            break
        extras.append(nxt)
        excluded.add(nxt.model_id)

    # Balanced gets the strongest verified pick, since it's the default tier
    # and takes the most traffic.
    picks = [first] + extras
    return {
        tier: picks[min(i, len(picks) - 1)]
        for i, tier in enumerate(("balanced", "fast", "powerful"))
    }
