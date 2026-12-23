"""The model names an app can ask for without knowing what is installed.

`local`, `local-alt` and `local-code` always mean a model on this machine.
Asking for one is asking for `local_only` as well. None of them is ever
swapped for another model unless the request says `fallback`.
"""

from __future__ import annotations

import logging
import re
import time

import httpx

from . import catalogue, local, macs, picker, private
from .config import Config
from .types import SidecarError

logger = logging.getLogger("llm_sidecar.choices")

LOCAL = "local"
LOCAL_ALT = "local-alt"
LOCAL_CODE = "local-code"
ALIASES = (LOCAL, LOCAL_ALT, LOCAL_CODE)


def _here(model: str, config: Config) -> bool:
    return private.why_not(model, config) is None


def installed(config: Config, second_mac: bool = False) -> list[str]:
    """Chat models on this machine, largest first. `second_mac` adds those on
    a second Mac that counts as local (`mac set --local on`)."""
    models = catalogue.ollama_models(config) + local.models(config)
    if second_mac:
        with private.local_only():
            models += macs.models(config)
    return [m for m in picker._local_for_tier(models, "powerful") if _here(m, config)]


def _general(config: Config) -> str | None:
    """A local model pinned to a tier, or else the largest installed one.

    A pin is returned without asking its server anything. A server short of
    memory can be slow to answer, and skipping the pin then would swap in
    another model silently. The call itself checks where the model runs."""
    for tier in (config.default_tier, "balanced", "powerful", "fast"):
        pinned = config.tier_model(tier)
        if pinned and local.is_local(pinned):
            return pinned
    have = installed(config)
    chosen = {macs._tail(r) for r in config.chosen_models or []}
    return next((m for m in have if macs._tail(m) in chosen), next(iter(have), None))


def _identity(model: str) -> tuple[str, str]:
    """(family, weights) from an id, so that one model installed in two
    runtimes is not offered as its own second opinion:
    `ollama/qwen3.6:35b` and `.../Qwen3.6-35B-A3B-4bit` are the same."""
    name = model.split("/")[-1].split("--")[-1].lower()
    family = re.match(r"[a-z]*", name).group()
    sized = re.match(r"(.*?)[-:_](\d+(?:\.\d+)?)b(?![a-z])", name)
    return family, f"{sized.group(1)}-{sized.group(2)}" if sized else name


def _runtime(model: str) -> str:
    return model.rsplit("/", 1)[0] if local.is_server_model(model) else "ollama"


def _on_second_mac(model: str, config: Config) -> bool:
    return macs.is_local_second(model, config)


def _alternative(config: Config, general: str) -> str | None:
    """A different model from `general`, preferring another family, and among
    those the same runtime, which can swap one for the other in memory."""
    if config.local_alt_model:
        chosen = config.local_alt_model
        if not (local.is_local(chosen) and _here(chosen, config)):
            raise SidecarError(f"local_alt_model {chosen} is not a model on this machine.")
        if _identity(chosen)[1] == _identity(general)[1]:
            raise SidecarError(f"local_alt_model {chosen} is the same model as local ({general}).")
        return chosen
    family, weights = _identity(general)
    others = [m for m in installed(config, second_mac=True) if _identity(m)[1] != weights]
    # Another family first, then one on the second Mac, which has no need to
    # swap with `local`, then one on the same runtime as `local`.
    others.sort(key=lambda m: (_identity(m)[0] == family, not _on_second_mac(m, config),
                               _runtime(m) != _runtime(general)))
    return next(iter(others), None)


def _code(config: Config) -> str | None:
    """`code_model`, which may be written as a bare Ollama tag."""
    name = config.code_model
    model = name if local.is_local(name) else f"ollama/{name}"
    # As with a pin: a server model is not dropped because its server is slow.
    return model if local.is_server_model(model) or model in installed(config) else None


def resolve(alias: str, config: Config) -> str:
    """The model a local name stands for. Raises SidecarError if there is none."""
    if alias == LOCAL_CODE:
        model = _code(config)
        why = f"the coding model {config.code_model!r} is not installed on this machine"
    else:
        model = _general(config)
        why = "no chat model is installed on this machine"
        if alias == LOCAL_ALT and model:
            model = _alternative(config, model)
            why = "only one local chat model is installed, so there is no second one"
    if not model:
        raise SidecarError(f"{alias}: {why}.")
    return model


def release(alias: str, model: str, config: Config) -> None:
    """Free an Ollama model once `local-alt` has answered, when `local` runs
    in another program. Ollama keeps a model for five minutes and the two
    cannot see each other's memory, so `local` would be refused as busy."""
    if alias != LOCAL_ALT or not model.startswith(local.OLLAMA_PREFIX):
        return
    if not local.is_server_model(_general(config) or ""):
        return              # Ollama swaps between its own models
    try:
        httpx.post(f"{config.ollama_host}/api/generate", timeout=30,
                   json={"model": model[len(local.OLLAMA_PREFIX):], "keep_alive": 0})
        # The unload is answered before the memory is back.
        for _ in range(20):
            held = httpx.get(f"{config.ollama_host}/api/ps", timeout=5).json()
            if not any(m.get("name") == model[len(local.OLLAMA_PREFIX):]
                       for m in held.get("models") or []):
                break
            time.sleep(0.5)
    except (httpx.HTTPError, ValueError):
        logger.warning("could not release %s from Ollama", model, exc_info=True)


def fallback_for(alias: str) -> str | None:
    """What to try when `alias` fails and the request allows a substitute.
    Never for local-alt: falling back to `local` would hand a second opinion
    to the model that gave the first."""
    return {LOCAL: LOCAL_ALT, LOCAL_CODE: LOCAL}.get(alias)
