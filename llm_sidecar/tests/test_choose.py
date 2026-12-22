"""Choosing models once for two Macs (choose.py)."""

from __future__ import annotations

import httpx
import pytest

from llm_sidecar import choices, choose, hardware, picker, private, pull, setup
from llm_sidecar.types import ModelInfo

from .test_macs import GIB, HERE, QWEN, cfg, net  # noqa: F401  (net is a fixture)

B = choose.Budget(33, 33)


@pytest.mark.parametrize("need,b,where", [
    (20, B, "either"), (40, B, "both"), (80, B, "none"),
    (40, choose.Budget(33, 61), "there"), (40, choose.Budget(61, 33), "here"),
    (20, choose.Budget(33, None), "here"), (40, choose.Budget(33, None), "none")])
def test_where_a_model_belongs(need, b, where):
    assert choose.place(need, b) == where


def test_qwen4_is_judged_by_what_it_occupies_not_its_files():
    c = choose._choice(f"mlx-community/{QWEN}", 33.0, B, {})
    assert c.where == "either" and c.memory_gib < 25


class UI(setup.UI):
    def __init__(self, answers=(), mode="ask", works=True):
        self.lines, self.ran, answers = [], [], list(answers)
        super().__init__(mode, out=self.lines.append, read=lambda q: answers.pop(0),
                         runner=lambda cmd: self.ran.append(cmd) or (0 if works else 1))

    @property
    def said(self):
        return "\n".join(self.lines)


@pytest.fixture
def two(net, monkeypatch):  # noqa: F811
    """Both Macs with 36 GB, and the second one's download API."""
    net.tasks, net.asked_for = [], []

    def admin(method, url, json=None, headers=None, **k):
        req = httpx.Request(method, url)
        if headers.get("Authorization") != "Bearer k":
            return httpx.Response(401, json={}, request=req)
        if url.endswith("/global-settings"):
            return httpx.Response(200, json={"system": {"total_memory_bytes": 36 * GIB}}, request=req)
        if url.endswith("/hf/download"):
            net.asked_for.append(json["repo_id"])
            net.tasks.append({"repo_id": json["repo_id"], "status": "downloading", "progress": 5})
            return httpx.Response(200, json={"success": True}, request=req)
        out = [dict(t) for t in net.tasks]
        for t in net.tasks:
            t["status"] = getattr(net, "ends", "completed")
            net.there.models[t["repo_id"]] = {"loaded": False, "size": 5 * GIB}
        return httpx.Response(200, json={"tasks": out}, request=req)

    monkeypatch.setattr(httpx, "request", admin)
    monkeypatch.setattr(hardware, "usable_gib", lambda hw=None: 33.0)
    monkeypatch.setattr(choose.time, "sleep", lambda s: None)
    monkeypatch.setattr(pull, "plan", lambda n, c: pull.Plan(n, "mlx", n, ["hf", "download", n], GIB))
    monkeypatch.setattr(pull, "_appear", lambda p, c, ui: "local/omlx/x")
    monkeypatch.setattr(pull, "lookup_hf", lambda r: {
        "org/New-MLX": {"size_bytes": 5 * GIB, "mlx": True},
        "org/Torch": {"size_bytes": 5 * GIB, "mlx": False}}.get(r))
    return net


def test_choosing_downloads_to_both_and_is_remembered(two):
    c, saved = cfg(), []
    ui = UI(["org/New-MLX", "y"])
    assert choose.run(c, [], ui, saved.append) == 0
    assert two.asked_for == ["org/New-MLX"] and ui.ran == [["hf", "download", "org/New-MLX"]]
    assert c.chosen_models == ["org/New-MLX"] and saved == [c]
    assert "33 GiB here, 33 GiB on mac2, 66 GiB together" in ui.said


def test_what_is_already_there_is_not_downloaded(two):
    ui = UI()
    assert choose.run(cfg(), [f"mlx-community/{QWEN}"], ui, lambda c: None) == 0
    assert not two.asked_for and not ui.ran


def test_no_download_without_a_yes(two):
    for ui in (UI(["n"]), UI(mode="check")):
        assert choose.run(cfg(), ["org/New-MLX"], ui, lambda c: None) == 1
        assert not two.asked_for and not ui.ran


def test_a_failed_download_is_said(two):
    two.ends = "failed"
    ui = UI(["y"])
    assert choose.run(cfg(), ["org/New-MLX"], ui, lambda c: None) == 1
    assert "org/New-MLX failed" in ui.said and "not everything is downloaded" in ui.said


def test_models_that_cannot_be_used_say_why(two):
    ui, saved = UI(), []
    assert choose.run(cfg(), ["org/Torch", "org/nope", "mlx-community/Qwen3-Coder-Next-4bit"],
                      ui, saved.append) == 1
    assert "not an MLX build" in ui.said and "not a public" in ui.said and "Open EXO on both Macs" in ui.said
    assert not saved


def test_without_the_other_mac_it_chooses_for_this_one(two):
    two.links = {}
    ui = UI(["y"])
    assert choose.run(cfg(), ["org/New-MLX"], ui, lambda c: None) == 0
    assert ui.ran and not two.asked_for


def test_routing_prefers_what_was_chosen(net, monkeypatch):  # noqa: F811
    monkeypatch.setattr(picker.catalogue, "ollama_models",
                        lambda c: [ModelInfo(id="ollama/huge:70b", name="", size_bytes=40 * GIB)])
    c = cfg()
    assert picker.candidates(c, "free", "powerful")[0] == "ollama/huge:70b"
    c.chosen_models = [f"mlx-community/{QWEN}"]
    assert picker.candidates(c, "free", "powerful") == [f"local/omlx/mlx-community--{QWEN}"]
    assert choices._general(c) == f"local/omlx/mlx-community--{QWEN}"
    c.chosen_models = ["org/not-downloaded"]
    assert picker.candidates(c, "free", "powerful")[0] == "ollama/huge:70b"


def test_a_chosen_model_only_the_other_mac_has_is_reachable(net, monkeypatch):  # noqa: F811
    monkeypatch.setattr(picker.catalogue, "ollama_models", lambda c: [])
    c = cfg()
    assert "local/mac2/Only-There-4bit" not in picker.candidates(c, "free")
    c.chosen_models = ["org/Only-There-4bit"]
    assert picker.candidates(c, "free") == ["local/mac2/Only-There-4bit"]
    with private.local_only():
        assert picker.candidates(c, "free") == [f"local/omlx/mlx-community--{QWEN}"]
