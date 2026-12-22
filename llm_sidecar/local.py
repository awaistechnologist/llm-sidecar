"""Local servers that speak the OpenAI API: oMLX, mlx-lm, mlx-vlm, LM Studio,
llama.cpp, vLLM, EXO.

Ollama was the only local runtime, reached through its own API (/api/tags,
/api/ps, /api/create). On Apple Silicon the MLX runtimes are the other half
of local inference, and some models only run there. They all serve the same
/v1/chat/completions the sidecar already sends, so the difference is small:
where the model list comes from, and what each server calls "do not think".

A server is declared, never guessed:

    llm-sidecar local add omlx http://127.0.0.1:8000

Its models are then `local/<server>/<model>`, and are treated exactly like
Ollama's: free, never billed, preferred when there is no cloud key, sized
against this machine's memory. `detect()` looks at the well-known ports and
reports what answers, but nothing is routed to a port the user did not name:
a prompt sent to whatever happens to listen on 8080 is a leak, not a feature.

Only the standard endpoints are assumed (/v1/models, /v1/chat/completions,
/v1/embeddings). oMLX's /v1/models/status adds size, context and what is in
memory, and its unload endpoint lets the image engine free memory; both are
used when present and their absence is normal.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from urllib.parse import quote, urlparse

import httpx

from .config import CACHE_DIR, Config
from .types import ModelInfo, SidecarError

logger = logging.getLogger("llm_sidecar.local")

PREFIX = "local/"
OLLAMA_PREFIX = "ollama/"
LOCAL_PREFIXES = (OLLAMA_PREFIX, PREFIX)

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")

# Where each runtime listens unless told otherwise. Used by detect() only.
WELL_KNOWN = (
    ("omlx", 8000), ("lmstudio", 1234), ("mlx", 8080), ("jan", 1337),
    ("exo", 52415),
)

# Every spelling of "answer without thinking" these servers use. Ollama and
# oMLX take reasoning_effort, mlx-vlm and oMLX take enable_thinking, and
# llama.cpp and vLLM read it from chat_template_kwargs. Sent together because
# a server ignores the ones it does not know; one that rejects them instead
# (HTTP 400/422) is asked again without them, and remembered in _plain only
# if that then works.
NO_THINK = {
    "reasoning_effort": "none",
    "enable_thinking": False,
    "chat_template_kwargs": {"enable_thinking": False},
}
_plain: set[str] = set()

# oMLX model types that answer chat requests. Anything else it reports
# (embedding, reranker, audio) is not a chat model whatever it is named.
CHAT_TYPES = ("llm", "vlm", "chat", "text")
EMBED_TYPES = ("embedding", "embeddings", "embed")
# For servers that list ids and nothing else: names that mean "this embeds".
# Listed as a chat model, bge-small would be the `fast` tier's first choice
# (it is the smallest thing installed) and fail every probe.
EMBED_NAMES = ("embed", "bge-", "e5-", "gte-", "minilm", "sentence-t5", "colbert")


def is_loopback(host: str) -> bool:
    """Whether a hostname is this machine. Parsed as an address, because
    "127.example.com" is somebody else's."""
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_unspecified


@dataclass(frozen=True)
class Server:
    name: str
    url: str                    # base, without /v1
    api_key: str | None = None
    thinking: bool = False      # let the sidecar's own calls think

    @property
    def on_this_machine(self) -> bool:
        host = (urlparse(self.url).hostname or "").lower()
        return is_loopback(host)

    @property
    def headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h


def is_local(model_id: str | None) -> bool:
    """True for anything that runs on the user's own hardware and bills
    nothing: Ollama, or a declared local server."""
    return bool(model_id) and model_id.startswith(LOCAL_PREFIXES)


def is_server_model(model_id: str | None) -> bool:
    return bool(model_id) and model_id.startswith(PREFIX)


def clean_url(url: str) -> str:
    """Base URL without a trailing slash or /v1, so both spellings a user
    might paste work."""
    url = (url if isinstance(url, str) else "").strip().rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3].rstrip("/")
    return url


def check_entry(name: str, url: str) -> str | None:
    """Why this server cannot be added, or None."""
    if not NAME_RE.match(name or ""):
        return ("A server name is lower-case letters, digits, - and _ "
                "(it becomes part of the model id: local/<name>/<model>).")
    try:
        parsed = urlparse(clean_url(url))
        # Reading the port is what checks it.
        ok = parsed.scheme in ("http", "https") and parsed.hostname and parsed.port != 0
    except ValueError:
        ok = False
    return None if ok else "Give the server's URL, e.g. http://127.0.0.1:8000"


def servers(config: Config) -> list[Server]:
    """The declared servers. An entry is a URL, or {url, api_key, thinking}."""
    out = []
    for name, spec in (config.local_servers or {}).items():
        if isinstance(spec, str):
            spec = {"url": spec}
        if not isinstance(spec, dict) or check_entry(name, spec.get("url") or ""):
            logger.warning(f"ignoring local server {name!r}: not a name and a URL")
            continue
        out.append(Server(name=name, url=clean_url(spec["url"]),
                          api_key=spec.get("api_key") or None,
                          thinking=bool(spec.get("thinking"))))
    return out


def server(config: Config, name: str) -> Server | None:
    return next((s for s in servers(config) if s.name == name), None)


def split(model_id: str) -> tuple[str, str]:
    """("omlx", "mlx-community/Qwen") from "local/omlx/mlx-community/Qwen".
    The model part keeps its own slashes: Hugging Face ids have one."""
    rest = model_id[len(PREFIX):]
    name, _, wire = rest.partition("/")
    return name, wire


def model_id(srv: Server | str, wire: str) -> str:
    return f"{PREFIX}{srv if isinstance(srv, str) else srv.name}/{wire}"


def resolve(model: str, config: Config) -> tuple[Server, str]:
    name, wire = split(model)
    srv = server(config, name)
    if srv is None or not wire:
        known = ", ".join(s.name for s in servers(config)) or "none"
        raise SidecarError(
            f"{model}: no local server named {name!r} (configured: {known}). "
            f"Add it with: llm-sidecar local add {name or '<name>'} <url>")
    return srv, wire


def route(model: str, config: Config) -> tuple[str, str, dict]:
    """(url, wire_model, headers), the same shape as client._route."""
    srv, wire = resolve(model, config)
    return f"{srv.url}/v1/chat/completions", wire, srv.headers


def no_think_fields(model: str, config: Config) -> dict:
    """What to add to a chat payload so a thinking model answers directly.
    Empty when the server was configured to think, or has refused them."""
    name, _ = split(model)
    srv = server(config, name)
    if srv is None or srv.thinking or name in _plain:
        return {}
    return dict(NO_THINK)


def refused_extras(model: str, payload: dict, status: int) -> bool:
    """The server rejected a request that carried the no-think fields: strip
    them and say it is worth one retry. Nothing is remembered yet. A 400 also
    means "prompt too long" and the like, so only a retry that succeeds shows
    the fields were the problem (see remember_plain)."""
    if status not in (400, 422) or not any(k in payload for k in NO_THINK):
        return False
    for k in NO_THINK:
        payload.pop(k, None)
    return True


def remember_plain(model: str) -> None:
    """This server answered only without the no-think fields: stop sending
    them to it."""
    _plain.add(split(model)[0])


# ── what a server has ────────────────────────────────────────────────────

_PARAMS = re.compile(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)\s?[bB](?![A-Za-z])")
_BITS = re.compile(r"(?:(\d+)[-_ ]?bit|[qQ](\d)(?![0-9]))")


def size_from_name(name: str) -> int:
    """A rough size in bytes from a name like Qwen3.6-35B-A3B-4bit, or 0.

    Most OpenAI-compatible servers list ids and nothing else. The picker
    orders local models by size (smallest for `fast`, largest otherwise) and
    the advisor checks them against memory, so a model with no size would be
    ranked as if it weighed nothing. Parameters times bits per weight is
    close enough for both, and the result is always labelled an estimate.

    The lookbehind skips "A3B" and "E2B": those are active or effective
    parameters, not what has to fit in memory."""
    p = _PARAMS.search(name)
    if not p:
        return 0
    b = _BITS.search(name)
    bits = float(next(g for g in b.groups() if g)) if b else 4.0
    # Half a bit over the nominal figure: quantised files keep some layers
    # at higher precision. Measured on two 4-bit MLX builds, both ~4.5.
    return int(float(p.group(1)) * 1e9 * (bits + 0.5) / 8)


def _get(srv: Server, path: str, timeout: float) -> dict | None:
    try:
        # Not through a proxy for a server on this machine: it would be handed
        # the key.
        r = httpx.get(f"{srv.url}{path}", headers=srv.headers, timeout=timeout,
                      **({"trust_env": False} if srv.on_this_machine else {}))
        if r.status_code != 200:
            return None
        data = r.json()
        return data if isinstance(data, dict) else None
    except (httpx.HTTPError, ValueError):
        return None


def _kind(model_type: str | None, name: str) -> str:
    t = (model_type or "").lower()
    if t in EMBED_TYPES or (not t and any(k in name.lower() for k in EMBED_NAMES)):
        return "embedding"
    if t and t not in CHAT_TYPES:
        return "other"
    return "chat"


def _same_file(a: str | None) -> str | None:
    """Key for "these two ids are one set of weights". oMLX lists a model
    found in a model folder and again in the Hugging Face cache; the paths
    only compare when the server is on this machine, hence realpath."""
    if not a:
        return None
    try:
        return os.path.realpath(a)
    except OSError:
        return a


# What each model occupied the last time a server reported it loaded.
#
# Before a model is loaded oMLX can only add up its files, and for a model
# it will partly keep on disk that is far off: Qwen4-35B was estimated at
# 34 GiB, called too big for a 36 GB machine, and then ran in 21. A size
# that was measured once is better than an estimate every time after.
_SIZES_FILE = CACHE_DIR / "local-model-sizes.json"


def _measured() -> dict:
    try:
        data = json.loads(_SIZES_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _remember(sizes: dict) -> None:
    try:
        _SIZES_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = _SIZES_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(sizes), encoding="utf-8")
        tmp.replace(_SIZES_FILE)
    except OSError:
        logger.debug("could not save measured model sizes", exc_info=True)


def listing(srv: Server, timeout: float = 2.0) -> list[dict] | None:
    """Every model a server offers, or None when it does not answer.

    Rows: {name, size_bytes, size_estimated, context_length, loaded, kind}.
    `loaded` is None where the server does not say."""
    data = _get(srv, "/v1/models", timeout)
    if data is None:
        return None
    if _is_exo(data):
        return _exo_listing(srv, timeout)
    rows: dict[str, dict] = {}
    for m in data.get("data") or []:
        name = m.get("id") if isinstance(m, dict) else None
        if not name or not isinstance(name, str):
            continue
        # llama.cpp describes the loaded model under `meta`: its size on
        # disk and the context it was started with.
        meta = m.get("meta") if isinstance(m.get("meta"), dict) else {}
        rows[name] = {
            "name": name,
            "size_bytes": int(meta.get("size") or 0) or size_from_name(name),
            "size_estimated": not meta.get("size"),
            "context_length": int(m.get("max_model_len") or m.get("context_length")
                                  or m.get("context_window") or meta.get("n_ctx") or 0),
            # mlx-vlm says this in the list itself; most servers do not.
            "loaded": m["loaded"] if isinstance(m.get("loaded"), bool) else None,
            "kind": _kind(m.get("model_type") or m.get("type"), name),
        }

    # oMLX: sizes it measured, what is in memory, and the real context.
    status = _get(srv, "/v1/models/status", timeout) if rows else None
    seen: dict[str, str] = {}
    for m in (status or {}).get("models") or []:
        row = rows.get(m.get("id")) if isinstance(m, dict) else None
        if row is None:
            continue
        # actual_size is what a loaded model occupies; before that the
        # server's estimate of what it will keep resident.
        size = m.get("actual_size") or m.get("resident_estimated_size") or m.get("estimated_size")
        if m.get("distributed"):
            # Split across Macs (split.py). What it occupies here is only a
            # part, so its size is that of the whole.
            row["split"] = (m.get("cluster") or {}).get("deployment_id") or row["name"]
            size = m.get("estimated_size")
        if size:
            row.update(size_bytes=int(size), size_estimated=bool(m.get("distributed")) or not m.get("actual_size"))
        row["loaded"] = bool(m.get("loaded"))
        row["context_length"] = int(m.get("model_context_length") or row["context_length"] or 0)
        row["kind"] = _kind(m.get("model_type"), row["name"])
        row["vision"] = str(m.get("model_type") or "").lower() == "vlm"
        if m.get("is_hidden"):
            row["kind"] = "other"
        key = _same_file(m.get("model_path"))
        if key:
            first = seen.get(key)
            if first is None:
                seen[key] = row["name"]
            else:
                # One set of weights under two ids. Keep the one in memory,
                # then the one the user named (a model folder), not the
                # cache copy with its generated id.
                keep, drop = first, row["name"]
                named = m.get("source_type") != "hf_cache"
                if (row["loaded"] and not rows[first]["loaded"]) or \
                        (named and not rows[first]["loaded"]):
                    keep, drop = row["name"], first
                seen[key] = keep
                rows.pop(drop, None)

    from . import split
    whole = {r["name"].split("--")[-1].lower() for r in rows.values() if not r.get("split")}
    for row in rows.values():
        # The same model as another row, which is the one to offer.
        if row.get("split") and row["name"].lower().removesuffix(split.SUFFIX) in whole:
            row["kind"] = "split"

    known = _measured()
    learned = False
    for row in rows.values():
        if row.get("split"):
            continue
        key = f"{srv.url}|{row['name']}"
        if not row["size_estimated"]:
            if known.get(key) != row["size_bytes"]:
                known[key], learned = row["size_bytes"], True
        elif key in known:
            row.update(size_bytes=int(known[key]), size_estimated=False)
    if learned:
        _remember(known)
    return list(rows.values())


# ── EXO ──────────────────────────────────────────────────────────────────
#
# EXO runs a model across several machines, and differs from every other
# server here in three ways. Its /v1/models is a catalogue of what it could
# download, 120 entries on a machine holding one. It answers a chat request
# only for a model it has an "instance" of, and makes one only when asked.
# And whether a model fits is a question about the cluster, which only EXO
# can answer.

EXO_READY = ("RunnerReady", "RunnerRunning")
# A cluster reading tens of GB over a network link. The wait is only paid
# when an instance has to be made.
EXO_PLACE_TIMEOUT = 300.0


def _is_exo(data: dict) -> bool:
    return any(m.get("owned_by") == "exo" for m in data.get("data") or [])


def is_cluster(srv: Server) -> bool:
    """True for a server that can run a model on other machines (EXO), and
    for one that did not answer the question: not knowing is not local."""
    if srv.name == "exo" or urlparse(srv.url).port == 52415:
        return True
    data = _get(srv, "/v1/models", 3.0)
    if data is None:
        # A server swapping models can take longer than that to answer.
        data = _get(srv, "/v1/models", 20.0)
    return data is None or _is_exo(data)


def _exo_instances(srv: Server, timeout: float = 5.0) -> tuple[dict[str, list[dict]], dict]:
    """({model: [{id, runners}]}, {runner id: state}) from EXO's state."""
    state = _get(srv, "/state", timeout) or {}
    out: dict[str, list[dict]] = {}
    for iid, wrapped in (state.get("instances") or {}).items():
        # {"MlxRingInstance": {...}}: one key, naming the kind.
        inst = next(iter(wrapped.values()), {}) if isinstance(wrapped, dict) else {}
        shards = inst.get("shardAssignments") or {}
        if shards.get("modelId"):
            out.setdefault(shards["modelId"], []).append(
                {"id": iid, "runners": list((shards.get("runnerToShard") or {}).keys())})
    runners = {rid: next(iter(v), "") if isinstance(v, dict) else str(v)
               for rid, v in (state.get("runners") or {}).items()}
    return out, runners


def _exo_listing(srv: Server, timeout: float) -> list[dict]:
    data = _get(srv, "/v1/models?status=downloaded", timeout) or {}
    running, _ = _exo_instances(srv, timeout)
    rows = []
    for m in data.get("data") or []:
        name = m.get("id") if isinstance(m, dict) else None
        if not name or not isinstance(name, str):
            continue
        megabytes = int(m.get("storage_size_megabytes") or 0)
        tasks = m.get("tasks") or []
        rows.append({
            "name": name,
            "size_bytes": megabytes * 1024 * 1024 or size_from_name(name),
            "size_estimated": not megabytes,
            "context_length": int(m.get("context_length") or 0),
            "loaded": name in running,
            # Image models are in the same list.
            "kind": "chat" if not tasks or "TextGeneration" in tasks else "other",
            "cluster": True,
        })
    return rows


def _exo_previews(srv: Server, wire: str) -> list[dict]:
    data = _get(srv, f"/instance/previews?model_id={quote(wire, safe='/')}", 20.0) or {}
    return [p for p in data.get("previews") or [] if isinstance(p, dict)]


def cluster_fit(config: Config, row: dict) -> dict | None:
    """Whether EXO can place this model now, in the advisor's terms, or
    None when the row is not EXO's or EXO does not say.

    Its own placement, not this machine's memory: the model may be meant
    for two machines, and EXO knows what the others have free."""
    if not row.get("cluster"):
        return None
    srv = server(config, row["server"])
    if srv is None:
        return None
    gib = row["size_bytes"] / 1024 ** 3
    state = _get(srv, "/state", 5.0) or {}
    memory = list((state.get("nodeMemory") or {}).values())

    def total(field: str) -> float:
        return sum(((m.get(field) or {}).get("inBytes") or 0) for m in memory) / 1024 ** 3

    shape = {"needs_gib": round(gib, 1), "usable_gib": round(total("ramAvailable"), 1),
             "nodes": len(memory)}
    if row.get("loaded"):
        return {"verdict": "fits", **shape}
    previews = _exo_previews(srv, row["name"])
    if not previews:
        return None
    if any(not p.get("error") for p in previews):
        return {"verdict": "fits", **shape}
    # No room now. Whether that is for good depends on what the cluster
    # has in all: something else may be loaded, and unloading it is a fix.
    return {"verdict": "tight" if gib < total("ramTotal") else "too_big", **shape}


# oMLX answers 409 while it is unloading the model asked for, which takes it
# a second or two. Asked again this often, for this long. Its other 409s, such
# as a model that failed to load, do not pass by waiting.
UNLOAD_POLL = 0.5
UNLOAD_WAIT = 10.0


def unloading(r: httpx.Response | None) -> bool:
    return r is not None and r.status_code == 409 and "unload is pending" in r.text


def after_unload(model: str, send) -> httpx.Response:
    """send(), again for as long as the server is still unloading the model."""
    until = time.time() + UNLOAD_WAIT
    while True:
        r = send()
        if not is_server_model(model) or not unloading(r) or time.time() > until:
            return r
        time.sleep(UNLOAD_POLL)


def needs_instance(response) -> bool:
    """EXO's answer to a request for a model it is not running."""
    if response is None or response.status_code != 404:
        return False
    try:
        return "no instance" in response.text.lower()
    except Exception:
        return False


def place(model: str, config: Config, timeout: float = EXO_PLACE_TIMEOUT) -> None:
    """Have EXO start an instance of a model and wait until it can answer.

    The placement is EXO's first workable one, which is the one its own
    dashboard offers first. Raises when the cluster has no room, saying
    what EXO said."""
    srv, wire = resolve(model, config)
    previews = _exo_previews(srv, wire)
    from . import cluster

    def workable() -> list[dict]:
        return [p for p in previews if not p.get("error") and p.get("instance")]
    usable = workable()
    if not usable and previews and cluster.make_room(config):
        # EXO measures memory every second or so.
        settle = time.time() + cluster.SETTLE
        while not usable and time.time() < settle:
            time.sleep(1.0)
            previews = _exo_previews(srv, wire)
            usable = workable()
    if not usable:
        why = next((p["error"] for p in previews if p.get("error")), "it offered no placement")
        raise SidecarError(
            f"EXO cannot start {wire} now: {why}. Free memory on the cluster "
            f"(llm-sidecar local unload) or add a machine.")
    before = {i["id"] for rows in _exo_instances(srv)[0].values() for i in rows}
    r = httpx.post(f"{srv.url}/instance", json={"instance": usable[0]["instance"]},
                   headers=srv.headers, timeout=30.0)
    r.raise_for_status()
    deadline = time.time() + timeout
    while time.time() < deadline:
        instances, runners = _exo_instances(srv)
        states = [runners.get(rid, "") for inst in instances.get(wire, []) for rid in inst["runners"]]
        cluster.started([i["id"] for i in instances.get(wire, []) if i["id"] not in before])
        if states and all(s in EXO_READY for s in states):
            return
        failed = [s for s in states if "Fail" in s]
        if failed:
            raise SidecarError(f"EXO could not load {wire}: {failed[0]}")
        time.sleep(1.0)
    raise SidecarError(f"EXO did not have {wire} ready after {timeout:.0f} s")


def unload_one(config: Config, model: str) -> bool:
    """Ask a model's server to drop it. True when it did.

    oMLX has POST /v1/models/<id>/unload; EXO deletes the instance. A
    server with neither answers 404 and is left alone: there is nothing
    else to ask."""
    srv, wire = resolve(model, config)
    try:
        r = httpx.post(f"{srv.url}/v1/models/{quote(wire, safe='')}/unload",
                       headers=srv.headers, timeout=15.0)
        if r.status_code == 200:
            return True
        instances, _ = _exo_instances(srv)
        done = False
        for inst in instances.get(wire, []):
            d = httpx.delete(f"{srv.url}/instance/{inst['id']}", headers=srv.headers, timeout=15.0)
            done = done or d.status_code == 200
        return done
    except httpx.HTTPError:
        logger.debug("could not unload %s", model, exc_info=True)
        return False


def models_raw(config: Config, timeout: float = 2.0) -> list[dict]:
    """Every model on every declared server, with `server` and `id` added."""
    out = []
    for srv in servers(config):
        for row in listing(srv, timeout) or []:
            out.append({**row, "server": srv.name, "id": model_id(srv, row["name"])})
    return out


def models(config: Config, timeout: float = 1.5) -> list[ModelInfo]:
    """Chat models on the declared servers, largest first. [] when none is
    running: like Ollama being off, a normal state."""
    from . import catalogue, private

    keep = [r for r in models_raw(config, timeout)
            if r["kind"] == "chat" and not catalogue.is_specialised(r["name"])
            and not (r.get("split") and private.model_here())]
    keep.sort(key=lambda r: r["size_bytes"], reverse=True)
    return [ModelInfo(id=r["id"], name=f"{r['name']} ({r['server']})",
                      context_length=r["context_length"], size_bytes=r["size_bytes"],
                      vision=r.get("vision", False))
            for r in keep]


def describe(model: str, config: Config) -> dict | None:
    """The listing row for one model id, or None if its server does not
    list it (or is not running)."""
    srv, wire = resolve(model, config)
    for row in listing(srv) or []:
        if row["name"] == wire:
            return {**row, "server": srv.name, "id": model}
    return None


def loaded(config: Config) -> list[str]:
    """Model ids the servers say are in memory now."""
    return [r["id"] for r in models_raw(config) if r["loaded"]]


def unload(config: Config, keep: str | None = None) -> list[str]:
    """Ask the servers to drop what they hold, except `keep`. Returns the
    ids that were dropped.

    oMLX and EXO can; see unload_one."""
    return [mid for mid in loaded(config) if mid != keep and unload_one(config, mid)]


# ── finding servers ──────────────────────────────────────────────────────


def _runtime(srv: Server, data: dict) -> str:
    owners = {m.get("owned_by") for m in data.get("data") or []}
    if "omlx" in owners:
        return "omlx"
    return next((o for o in owners if isinstance(o, str) and o not in ("user", "organization")), "") or ""


def detect(config: Config | None = None, timeout: float = 0.6) -> list[dict]:
    """Servers answering /v1/models on this machine's well-known ports.

    Reads a model list from loopback and nothing else; sends no prompt and
    saves nothing. The caller decides what to add."""
    declared = {s.url for s in servers(config)} if config else set()
    out, seen = [], set()
    for guess, port in WELL_KNOWN:
        url = f"http://127.0.0.1:{port}"
        if url in seen:
            continue
        srv = Server(name=guess, url=url)
        data = _get(srv, "/v1/models", timeout)
        if data is None or not isinstance(data.get("data"), list):
            continue
        seen.add(url)
        names = [m.get("id") for m in data["data"] if m.get("id")]
        if _is_exo(data):
            # Not its catalogue: what it has downloaded.
            names = [r["name"] for r in _exo_listing(srv, timeout)]
        out.append({"name": _runtime(srv, data) or guess, "url": url,
                    "models": names,
                    "configured": url in declared or url.replace("127.0.0.1", "localhost") in declared})
    return out


def status(config: Config) -> list[dict]:
    """One row per declared server, for `status` and the allowances report."""
    out = []
    for srv in servers(config):
        rows = listing(srv)
        out.append({
            "name": srv.name, "url": srv.url, "running": rows is not None,
            "on_this_machine": srv.on_this_machine,
            "models": len([r for r in rows or [] if r["kind"] == "chat"]),
            "loaded": len([r for r in rows or [] if r["loaded"]]),
        })
    return out
