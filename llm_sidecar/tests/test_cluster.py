"""EXO and oMLX sharing two Macs' memory (cluster.py). The fake EXO is
test_exo's, with downloads; its shapes are from EXO 1.0.71's source."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from llm_sidecar import choose, client, cluster, config as config_mod, local, picker
from llm_sidecar.config import Config

from .test_choose import UI
from .test_exo import EXO, GIB, Cluster, card

OMLX = "http://127.0.0.1:8000"
SMALL, BIG = "small-27B", "org/Big-80B-4bit"
ASK = [{"role": "user", "content": "hi"}]


class Both(Cluster):
    """One pool of memory: what oMLX holds EXO cannot have, and the reverse."""
    def __init__(self):
        super().__init__()
        self.catalogue.append(card(BIG, 45 * 1024))
        self.downloaded = {BIG}
        self.total, self.omlx_loaded, self.omlx_busy = 60, False, 0
        self.nodes, self.exo_up, self.progress, self.fails = ["a", "b"], True, {}, False

    @property
    def free_gib(self):
        return self.total - 20 * self.omlx_loaded - 45 * len(self.instances)

    @free_gib.setter
    def free_gib(self, v):
        pass

    def get(self, url, headers=None, timeout=None, **k):
        if url.startswith(OMLX):
            path = url[len(OMLX):]
            return self._json("GET", url, 200, {
                "/v1/models": {"data": [{"id": SMALL, "owned_by": "omlx"}]},
                "/v1/models/status": {"models": [{"id": SMALL, "loaded": self.omlx_loaded, "model_type": "llm",
                                                  "actual_size": 20 * GIB}]},
                "/api/status": {"active_requests": self.omlx_busy, "waiting_requests": 0,
                                "model_memory_used": 0, "model_memory_max": 30 * GIB}}.get(path, {}))
        if not self.exo_up:
            raise httpx.ConnectError("refused")
        r = super().get(url, headers, timeout)
        body = r.json()
        if url.endswith("/state"):
            body["nodeMemory"] = {n: {"ramTotal": {"inBytes": 36 * GIB}} for n in self.nodes}
            body["runners"] = {f"r-{i}": {self.runner_state: {}} for i in self.instances}
            body["downloads"] = {}
            for n, (model, done) in self.progress.items():
                meta = {"nodeId": n, "shardMetadata": {"PipelineShardMetadata": {"modelCard": {"modelId": model}}}}
                kind = "DownloadFailed" if self.fails else "DownloadCompleted" if done >= 1 else "DownloadOngoing"
                body["downloads"][n] = [{kind: {**meta, "errorMessage": "disk full", "downloadProgress": {
                    "total": {"inBytes": 100}, "downloaded": {"inBytes": int(done * 100)}}}}]
                self.progress[n] = (model, done + 0.5)
        for p in body.get("previews") or []:
            if p["error"]:
                p["instance"] = None
            else:
                p["instance"]["MlxRingInstance"]["shardAssignments"] = {
                    "nodeToRunner": {"a": "ra", "b": "rb"}, "runnerToShard": {"ra": {"part": 1}, "rb": {"part": 2}}}
        return self._json("GET", url, r.status_code, body)

    def post(self, url, json=None, headers=None, timeout=None, **k):
        if url.startswith(OMLX):
            if url.endswith("/unload"):
                self.omlx_loaded = False
                return self._json("POST", url, 200, {})
            if self.free_gib < 20 and not self.omlx_loaded:
                return self._json("POST", url, 507, {"detail": "does not fit"})
            self.omlx_loaded = True
            return self._json("POST", url, 200, {"choices": [{"message": {"content": "OK"}}], "usage": {}})
        if not self.exo_up:
            raise httpx.ConnectError("refused")
        if url.endswith("/download/start"):
            self.posts.append(("/download/start", json))
            self.progress[json["targetNodeId"]] = (self.catalogue[-1]["id"], 0.0)
            return self._json("POST", url, 200, {})
        if url.endswith("/models/add"):
            self.posts.append(("/models/add", json))
            self.catalogue.append(card(json["model_id"], 45 * 1024))
            return self._json("POST", url, 200, {})
        return super().post(url, json, headers, timeout)


@pytest.fixture
def both(monkeypatch, tmp_path):
    c = Both()
    for verb in ("get", "post", "delete"):
        monkeypatch.setattr(httpx, verb, getattr(c, verb))
    monkeypatch.setattr(local.time, "sleep", lambda s: None)
    monkeypatch.setattr(config_mod, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(cluster, "SETTLE", 0.2)
    return c


def cfg(**k):
    return Config(local_servers={"omlx": OMLX, "exo": EXO}, cache_enabled=False,
                  ledger_enabled=False, retry_delays=(), **k)


def test_a_big_model_takes_the_memory_and_a_small_one_takes_it_back(both):
    c = cfg()
    client.complete(ASK, f"local/omlx/{SMALL}", c)
    assert both.omlx_loaded
    client.complete(ASK, f"local/exo/{BIG}", c)
    assert both.instances and not both.omlx_loaded
    client.complete(ASK, f"local/omlx/{SMALL}", c)
    assert both.omlx_loaded and not both.instances


def test_the_probe_takes_it_back_too(both):
    client.complete(ASK, f"local/exo/{BIG}", cfg())
    assert picker.pretest(f"local/omlx/{SMALL}", cfg()) == (True, None)
    assert not both.instances


def test_a_stream_takes_it_back_too(both, monkeypatch):
    client.complete(ASK, f"local/exo/{BIG}", cfg())
    real = httpx.AsyncClient

    def handle(request):
        r = both.post(str(request.url), json={"model": SMALL})
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"O"}}]}\n\ndata: [DONE]\n\n') \
            if r.status_code == 200 else httpx.Response(r.status_code, content=r.content)
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: real(transport=httpx.MockTransport(handle)))

    async def go():
        return [e async for e in client.stream(ASK, f"local/omlx/{SMALL}", cfg())]
    assert asyncio.run(go()) == [{"type": "token", "text": "O"}]
    assert not both.instances


def test_a_busy_model_is_not_unloaded(both):
    both.omlx_loaded, both.omlx_busy = True, 1
    with pytest.raises(Exception, match="cannot start"):
        client.complete(ASK, f"local/exo/{BIG}", cfg())
    assert both.omlx_loaded
    both.omlx_loaded = False
    client.complete(ASK, f"local/exo/{BIG}", cfg())
    both.runner_state = "RunnerRunning"
    with pytest.raises(httpx.HTTPStatusError):
        client.complete(ASK, f"local/omlx/{SMALL}", cfg())
    assert both.instances


def test_an_instance_the_user_started_is_left_alone(both):
    both.instances["theirs"] = BIG
    with pytest.raises(httpx.HTTPStatusError):
        client.complete(ASK, f"local/omlx/{SMALL}", cfg())
    assert "theirs" in both.instances


def test_what_is_missing_is_said(both):
    assert cluster.why_not(cfg()) == ""
    both.nodes = ["a"]
    assert "has not found the other Mac" in cluster.why_not(cfg())
    both.exo_up = False
    with pytest.raises(cluster.ClusterError, match="EXO is not running on this Mac"):
        client.complete(ASK, f"local/exo/{BIG}", cfg())
    assert "local add exo" in cluster.why_not(Config())


def test_downloading_gives_each_mac_its_part(both):
    ui = UI()
    both.omlx_loaded = True                # in the way, and idle
    assert cluster.fetch(BIG, cfg(), ui)
    assert [p for p in both.posts if p[0] == "/download/start"] == [
        ("/download/start", {"targetNodeId": "a", "shardMetadata": {"part": 1}}),
        ("/download/start", {"targetNodeId": "b", "shardMetadata": {"part": 2}})]
    both.fails = True
    assert not cluster.fetch(BIG, cfg(), ui) and "disk full" in ui.said


def test_a_model_exo_does_not_know_is_added_first(both):
    assert cluster.fetch("org/Unheard-Of", cfg(), UI())
    assert ("/models/add", {"model_id": "org/Unheard-Of"}) in both.posts


def test_split_models_are_for_the_powerful_tier(both, monkeypatch):
    monkeypatch.setattr(picker.catalogue, "ollama_models", lambda c: [])
    c = cfg(chosen_models=[BIG, f"org/{SMALL}"])
    assert picker.candidates(c, "free", "powerful")[0] == f"local/exo/{BIG}"
    assert picker.candidates(c, "free", "balanced")[0] == f"local/omlx/{SMALL}"


def test_choosing_a_model_for_both(both, monkeypatch):
    monkeypatch.setattr(choose, "budget", lambda there: choose.Budget(33, 33))
    monkeypatch.setattr(choose.pull, "lookup_hf", lambda r: {"size_bytes": 45 * GIB, "mlx": True})
    both.downloaded = set()
    c, ui = cfg(), UI(["y"])
    assert choose.run(c, [BIG], ui, lambda c: None) == 0
    assert "split across both Macs" in ui.said and both.progress and c.chosen_models == [BIG]
