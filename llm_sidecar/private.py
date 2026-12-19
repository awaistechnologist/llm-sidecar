"""`local_only`: a request that must not leave this machine.

An app that promises its users "nothing leaves your Mac" cannot keep that
with `auto`, which follows pins and budgets anyone can change. With
`local_only` set, the sidecar sends your content only to a model running on
this machine and does no web search or page read, or refuses and says why.
(It may still refresh the public list of cloud models, which sends nothing
of yours.)

The flag is checked where data would leave (the model call, the embedding
call, search and page reads), not only where the request arrives, so a path
nobody thought of still refuses. Pass it as `local_only` on a chat,
embeddings or rank request, as the `X-Sidecar-Local-Only: 1` header on any
request, or in code with `with llm_sidecar.local_only():`.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
from urllib.parse import urlparse
from urllib.request import proxy_bypass_environment

from .config import Config
from .types import SidecarError

HEADER = "x-sidecar-local-only"
_flag: contextvars.ContextVar[bool] = contextvars.ContextVar("llm_sidecar_local_only", default=False)


class LocalOnlyError(SidecarError):
    """A local_only request asked for something that leaves this machine."""


def active() -> bool:
    return _flag.get()


def require() -> None:
    """Turn the rule on for the rest of this request. There is no way to turn
    it off again from inside: a later step must not be able to widen it."""
    _flag.set(True)


@contextlib.contextmanager
def local_only(on: bool = True):
    token = _flag.set(_flag.get() or bool(on))
    try:
        yield
    finally:
        _flag.reset(token)


def forbid(what: str) -> None:
    if active():
        raise LocalOnlyError(f"local_only: {what} would leave this machine.")


def in_context(fn):
    """`fn` for a worker thread, carrying the caller's context. Threads start
    with an empty one, which would drop the rule for whatever they call."""
    ctx = contextvars.copy_context()
    return lambda *a, **k: ctx.copy().run(fn, *a, **k)


def _loopback(url: str) -> bool:
    host = (urlparse(url if "//" in url else f"//{url}").hostname or "").lower()
    from . import local
    return local.is_loopback(host)


def _proxied(url: str) -> bool:
    """A proxy in the environment is used even for localhost unless it is
    listed in NO_PROXY, and then the request leaves after all."""
    proxies = [k for k in ("http_proxy", "https_proxy", "all_proxy")
               if os.environ.get(k) or os.environ.get(k.upper())]
    if not proxies:
        return False
    return not proxy_bypass_environment(urlparse(url if "//" in url else f"//{url}").netloc)


def why_not(model: str, config: Config) -> str | None:
    """Why calling `model` would leave this machine, or None if it would not."""
    from . import catalogue, local

    if model.startswith(local.OLLAMA_PREFIX):
        url = config.ollama_host
        if not _loopback(url):
            return f"Ollama is configured at {url}, not on this machine"
        name = model[len(local.OLLAMA_PREFIX):]
        # Ollama can serve a model that runs on ollama.com behind the same
        # local address.
        tag = name.rsplit(":", 1)[-1] if ":" in name else ""
        if tag == "cloud" or tag.endswith("-cloud"):
            return "it is an Ollama cloud model"
        installed = catalogue.ollama_models_raw(config)
        if not installed:
            return "Ollama could not be asked whether it runs here"
        if any(m.get("remote_host") for m in installed
               if m.get("name") in (name, f"{name}:latest")):
            return "it is an Ollama cloud model"
    elif local.is_server_model(model):
        try:
            srv, _ = local.resolve(model, config)
        except SidecarError as e:
            return str(e)
        url = srv.url
        if not srv.on_this_machine:
            return f"the server {srv.name!r} is at {url}, not on this machine"
        # EXO answers locally and may run the model across other machines.
        if local.is_cluster(srv):
            return (f"{srv.name!r} may use other machines (EXO), or did not answer "
                    "when asked")
    else:
        return "it is a cloud model"
    if _proxied(url):
        return "a proxy is set for this address (add it to NO_PROXY)"
    return None


def check_messages(messages: list[dict]) -> None:
    """A model server may fetch a picture given by address, which tells that
    address about the request."""
    if not active():
        return
    for m in messages:
        parts = m.get("content")
        for part in parts if isinstance(parts, list) else []:
            image = part.get("image_url") if isinstance(part, dict) else None
            url = image.get("url") if isinstance(image, dict) else image
            if isinstance(url, str) and not url.startswith("data:"):
                forbid("fetching an image by its address")


def check_model(model: str, config: Config) -> None:
    if active() and (why := why_not(model, config)):
        raise LocalOnlyError(f"local_only: {model} was refused: {why}.")
