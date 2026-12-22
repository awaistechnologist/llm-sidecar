"""EXO as a local server. A fake cluster that behaves as EXO 1.0.71 was
seen to: a catalogue at /v1/models, a 404 for a model with no instance,
previews that carry an error when memory is short."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from llm_sidecar import cli, client, hardware, local, picker
from llm_sidecar import config as config_mod
from llm_sidecar.config import Config
from llm_sidecar.types import SidecarError

EXO = "http://127.0.0.1:52415"
GIB = 1024 ** 3
QWEN = "mlx-community/Qwen3.6-35B-A3B-4bit"
HUGE = "mlx-community/MiniMax-M2.7-4bit"
MODEL = f"local/exo/{QWEN}"


def card(name, megabytes, tasks=("TextGeneration",)):
    return {"id": name, "object": "model", "owned_by": "exo", "context_length": 262144,
            "storage_size_megabytes": megabytes, "tasks": list(tasks)}


class Cluster:
    def __init__(self):
        self.catalogue = [card(QWEN, 19457), card(HUGE, 122721), card("flux-image", 12000, ("TextToImage",)),
                          card("mlx-community/Never-Downloaded-4bit", 4000)]
        self.downloaded = {QWEN, HUGE, "flux-image"}
        self.instances: dict[str, str] = {}        # instance id -> model
        self.runner_state = "RunnerReady"
        self.free_gib, self.total_gib = 26, 72     # two machines
        self.posts: list[tuple[str, dict]] = []
        self.deleted: list[str] = []

    def _json(self, method, url, status, body):
        return httpx.Response(status, json=body, request=httpx.Request(method, url))

    def get(self, url, headers=None, timeout=None, **k):
        path = url[len(EXO):]
        if path == "/v1/models":
            return self._json("GET", url, 200, {"object": "list", "data": self.catalogue})
        if path == "/v1/models?status=downloaded":
            return self._json("GET", url, 200, {"object": "list", "data": [
                m for m in self.catalogue if m["id"] in self.downloaded]})
        if path == "/state":
            return self._json("GET", url, 200, {
                "instances": {iid: {"MlxRingInstance": {"instanceId": iid, "shardAssignments": {
                    "modelId": model, "runnerToShard": {f"r-{iid}": {}}}}}
                    for iid, model in self.instances.items()},
                "runners": {**{f"r-{iid}": {self.runner_state: {}} for iid in self.instances},
                            "r-stale": {"RunnerReady": {}}},
                "nodeMemory": {"a": {"ramTotal": {"inBytes": 36 * GIB}, "ramAvailable": {"inBytes": self.free_gib * GIB}},
                               "b": {"ramTotal": {"inBytes": 36 * GIB}, "ramAvailable": {"inBytes": 0}}}})
        if path.startswith("/instance/previews?model_id="):
            model = path.split("=", 1)[1]
            size = next(m["storage_size_megabytes"] for m in self.catalogue if m["id"] == model) / 1024
            error = None if size <= self.free_gib else "No cycles found with sufficient memory"
            return self._json("GET", url, 200, {"previews": [
                {"model_id": model, "sharding": s, "instance_meta": "MlxRing", "error": error,
                 "instance": {"MlxRingInstance": {"plan": f"{s}:{model}"}}}
                for s in ("Pipeline", "Tensor")]})
        return self._json("GET", url, 404, {"detail": "Not Found"})

    def post(self, url, json=None, headers=None, timeout=None, **k):
        path = url[len(EXO):]
        self.posts.append((path, dict(json or {})))
        if path == "/instance":
            model = json["instance"]["MlxRingInstance"]["plan"].split(":", 1)[1]
            self.instances[f"i{len(self.instances) + 1}"] = model
            return self._json("POST", url, 200, {"message": "Command received."})
        if path == "/v1/chat/completions":
            if json["model"] not in self.instances.values():
                return self._json("POST", url, 404, {"error": {
                    "message": f"No instance found for model {json['model']}", "code": 404}})
            return self._json("POST", url, 200, {
                "choices": [{"message": {"content": "OK", "tool_calls": None}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}})
        return self._json("POST", url, 404, {"detail": "Not Found"})

    def delete(self, url, headers=None, timeout=None, **k):
        iid = url.rsplit("/", 1)[1]
        self.deleted.append(iid)
        self.instances.pop(iid, None)
        return self._json("DELETE", url, 200, {"message": "ok"})


@pytest.fixture
def exo(monkeypatch, tmp_path):
    c = Cluster()
    monkeypatch.setattr(config_mod, "CACHE_DIR", tmp_path)   # started instances are recorded there
    monkeypatch.setattr(httpx, "get", c.get)
    monkeypatch.setattr(httpx, "post", c.post)
    monkeypatch.setattr(httpx, "delete", c.delete)
    monkeypatch.setattr(local, "_plain", set())
    monkeypatch.setattr(local.time, "sleep", lambda s: None)
    return c


@pytest.fixture
def cfg():
    return Config(local_servers={"exo": EXO}, cache_enabled=False, ledger_enabled=False,
                  retry_delays=())


# ── what it has ──────────────────────────────────────────────────────────


def test_only_what_is_downloaded_is_listed_with_its_real_size(exo, cfg):
    rows = {r["name"]: r for r in local.models_raw(cfg)}
    assert set(rows) == {QWEN, HUGE, "flux-image"}          # not the catalogue
    assert rows[QWEN]["size_bytes"] == 19457 * 1024 * 1024 and not rows[QWEN]["size_estimated"]
    assert rows[QWEN]["context_length"] == 262144 and rows[QWEN]["loaded"] is False
    assert rows["flux-image"]["kind"] == "other"
    assert [m.id for m in local.models(cfg)] == [f"local/exo/{HUGE}", MODEL]


def test_a_model_with_an_instance_is_loaded(exo, cfg):
    exo.instances["i9"] = QWEN
    assert local.loaded(cfg) == [MODEL]


def test_detect_reports_the_downloads_and_not_the_catalogue(exo):
    (found,) = local.detect(Config())
    assert found["name"] == "exo" and set(found["models"]) == {QWEN, HUGE, "flux-image"}


def test_whether_a_model_fits_is_exos_answer_for_the_cluster(exo, cfg, monkeypatch):
    """A 16 GB machine: this model would be too big for it, and EXO has a
    second machine."""
    monkeypatch.setattr(hardware, "probe", lambda: {
        "system": "Darwin", "total_ram_gib": 16.0, "unified_memory": True})
    by_id = {r["id"]: r for r in hardware.advise(cfg)}
    assert by_id[MODEL]["verdict"] == "fits" and by_id[MODEL]["nodes"] == 2
    assert by_id[f"local/exo/{HUGE}"]["verdict"] == "too_big"      # 120 GiB, cluster has 72
    exo.free_gib = 10                # something else is loaded
    assert {r["id"]: r for r in hardware.advise(cfg)}[MODEL]["verdict"] == "tight"


# ── running a model ──────────────────────────────────────────────────────


def test_the_first_call_starts_an_instance_and_then_answers(exo, cfg):
    done = client.complete([{"role": "user", "content": "hi"}], MODEL, cfg)
    assert done.text == "OK" and done.tool_calls == []
    paths = [p for p, _ in exo.posts]
    assert paths == ["/v1/chat/completions", "/instance", "/v1/chat/completions"]
    assert exo.posts[1][1] == {"instance": {"MlxRingInstance": {"plan": f"Pipeline:{QWEN}"}}}
    client.complete([{"role": "user", "content": "again"}], MODEL, cfg)
    assert [p for p, _ in exo.posts].count("/instance") == 1       # and only the first


def test_a_cluster_with_no_room_says_what_exo_said(exo, cfg):
    with pytest.raises(SidecarError, match="No cycles found with sufficient memory"):
        client.complete([{"role": "user", "content": "hi"}], f"local/exo/{HUGE}", cfg)
    assert "/instance" not in [p for p, _ in exo.posts]


def test_a_runner_that_fails_to_load_is_an_error_not_a_wait(exo, cfg):
    exo.runner_state = "RunnerFailed"
    with pytest.raises(SidecarError, match="could not load"):
        local.place(MODEL, cfg)


def test_a_runner_that_never_gets_ready_times_out(exo, cfg):
    exo.runner_state = "RunnerLoading"
    with pytest.raises(SidecarError, match="ready after"):
        local.place(MODEL, cfg, timeout=0.05)


def test_the_probe_starts_an_instance_too(exo, cfg):
    assert picker.pretest(MODEL, cfg) == (True, None)
    assert "/instance" in [p for p, _ in exo.posts]


def test_a_stream_starts_an_instance_and_starts_over(exo, cfg):
    class Resp:
        def __init__(self, status, lines):
            self.status_code, self.lines = status, lines
            self.text = "No instance found for model x" if status == 404 else ""

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def aread(self):
            return b""

        def raise_for_status(self):
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("404", request=httpx.Request("POST", EXO), response=self)

        async def aiter_lines(self):
            for line in self.lines:
                yield line

    class Http:
        calls = 0

        def stream(self, method, url, json=None, headers=None):
            Http.calls += 1
            if QWEN not in exo.instances.values():
                return Resp(404, [])
            return Resp(200, ['data: {"choices": [{"delta": {"content": "hi"}}]}', "data: [DONE]"])

        async def aclose(self):
            pass

    async def drain():
        return [e async for e in client.stream([{"role": "user", "content": "x"}], MODEL, cfg,
                                               client=Http())]

    events = asyncio.run(drain())
    assert [e.get("text") for e in events if e["type"] == "token"] == ["hi"]
    assert Http.calls == 2 and exo.instances


# ── freeing it ───────────────────────────────────────────────────────────


def test_unloading_deletes_the_instance(exo, cfg):
    exo.instances.update(i1=QWEN, i2=HUGE)
    assert local.unload(cfg, keep=MODEL) == [f"local/exo/{HUGE}"]
    assert exo.deleted == ["i2"] and list(exo.instances.values()) == [QWEN]


def test_the_unload_command(exo, cfg, monkeypatch, capsys):
    from llm_sidecar import config as config_mod
    monkeypatch.setattr(config_mod, "load", lambda: cfg)
    exo.instances["i1"] = QWEN
    assert cli.main(["local", "unload", "local/exo/nope"]) == 1
    assert "In memory now: " + MODEL in capsys.readouterr().err
    assert cli.main(["local", "unload"]) == 0 and exo.instances == {}
    assert f"unloaded {MODEL}" in capsys.readouterr().out
    assert cli.main(["local", "unload"]) == 0
    assert "Nothing is in memory" in capsys.readouterr().out
