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
import socket
from dataclasses import replace
from urllib.parse import urlparse
from urllib.request import proxy_bypass_environment

from .config import Config
from .types import SidecarError

HEADER = "x-sidecar-local-only"
_flag: contextvars.ContextVar[bool] = contextvars.ContextVar("llm_sidecar_local_only", default=False)
# Less than the rule above: the model must be on this machine, but looking
# something up on the web is allowed. What the names `local`, `local-alt` and
# `local-code` mean where the operation is itself a web search.
_model_here: contextvars.ContextVar[bool] = contextvars.ContextVar("llm_sidecar_model_here", default=False)


class LocalOnlyError(SidecarError):
    """A local_only request asked for something that leaves this machine."""


def active() -> bool:
    return _flag.get()


def model_here() -> bool:
    """Whether this request's model must run on this machine. True under the
    full rule as well."""
    return _flag.get() or _model_here.get()


def require_model_here() -> None:
    """As require(), for the model alone."""
    _model_here.set(True)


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


async def stream(events, on: bool):
    """The events of an async generator, with every step of it under the rule
    when `on`. Setting the rule around the whole loop would leave it set in
    the caller between two events; checking it only beforehand leaves the
    generator, which has not started yet, without it."""
    try:
        while True:
            with local_only(on):
                try:
                    event = await anext(events)
                except StopAsyncIteration:
                    return
            yield event
    finally:
        with local_only(on):
            await events.aclose()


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


_PROXY = "a proxy is set for this address (add it to NO_PROXY)"


def _not_running(srv) -> bool:
    """Whether nothing listens at the server's address: it refuses the
    connection. Slow or silent is not this."""
    url = urlparse(srv.url)
    try:
        socket.create_connection((url.hostname, url.port or 80), timeout=2).close()
    except ConnectionRefusedError:
        return True
    except OSError:
        return False
    return False


def _covered_by_second_mac(srv, config: Config) -> bool:
    """Whether a server that is switched off is the one a second Mac, counted
    as local, stands in for. Nothing can run the request here then, so it can
    only go to that Mac (the cable, no split) or fail. A server that is merely
    slow, or may be EXO, is not this."""
    from . import macs
    mac = macs.second(config)
    return bool(mac and mac.local and mac.use == "auto" and srv.name == mac.pairs_with
                and srv.name != "exo" and urlparse(srv.url).port != 52415 and _not_running(srv))


def _split_stays_local(srv, wire: str, config: Config) -> bool:
    """Whether a model cut across two Macs is still inside the local setup:
    the second Mac counts as local, and the halves talk over the cable."""
    from . import macs, split
    mac = macs.second(config)
    if mac is None or not mac.local or mac.use == "off" or srv.name != mac.pairs_with:
        return False
    view = macs.look(srv, macs.HERE_TIMEOUT)
    row = split.row_for(view, wire) if view else None
    return row is not None and not split.off_the_cable(replace(mac, network=False), view, row)


def why_not(model: str, config: Config) -> str | None:
    """Why calling `model` would leave this machine, or None if it would not."""
    from . import catalogue, local, macs

    if model.startswith(local.OLLAMA_PREFIX):
        url = config.ollama_host
        if not _loopback(url):
            return f"Ollama is configured at {url}, not on this machine"
        if _proxied(url):
            return _PROXY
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
               if str(m.get("name")).removesuffix(":latest") == name.removesuffix(":latest")):
            return "it is an Ollama cloud model"
    elif macs.is_local_second(model, config):
        pass                # the cable only: macs.first() enforces it
    elif local.is_server_model(model):
        try:
            srv, _ = local.resolve(model, config)
        except SidecarError as e:
            return str(e)
        url = srv.url
        if not srv.on_this_machine:
            return f"the server {srv.name!r} is at {url}, not on this machine"
        if _proxied(url):
            return _PROXY       # before it is asked anything, with its key
        if _covered_by_second_mac(srv, config):
            return None
        # EXO answers locally and may run the model across other machines.
        if local.is_cluster(srv):
            return (f"{srv.name!r} may use other machines (EXO), or did not answer "
                    "when asked")
        # Nor does oMLX keep a prompt here for a model split across Macs.
        from . import split
        elsewhere = split.leaves_this_mac(srv, local.split(model)[1])
        if elsewhere and not _split_stays_local(srv, local.split(model)[1], config):
            return "it is split across two Macs"
        if elsewhere is None:
            return f"{srv.name!r} did not say whether it runs here or split across two Macs"
    else:
        return "it is a cloud model"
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
    from . import choices
    if model in choices.ALIASES:
        # Resolved long before this. Anything unknown goes to the cloud, and
        # these names promise the opposite.
        raise LocalOnlyError(f"{model} was not resolved to a model on this machine.")
    if model_here() and (why := why_not(model, config)):
        raise LocalOnlyError(f"local_only: {model} was refused: {why}.")
