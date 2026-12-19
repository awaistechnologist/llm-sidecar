"""llm-sidecar pull. The hub, the Ollama registry and the download commands
are all stand-ins: nothing is fetched."""

from __future__ import annotations

import httpx
import pytest

from llm_sidecar import catalogue, cli, hardware, local, pull, setup
from llm_sidecar.config import Config

GIB = 1024 ** 3
OMLX = "http://127.0.0.1:8000"

HUB = {
    "mlx-community/Good-9B-4bit": {"tags": ["mlx", "safetensors"], "siblings": [
        {"rfilename": "model.safetensors", "size": 5 * GIB}, {"rfilename": "config.json", "size": 900}]},
    "mlx-community/Huge-95B": {"tags": ["mlx"], "siblings": [
        {"rfilename": "model.safetensors", "size": 55 * GIB}]},
    "org/Thing-GGUF": {"tags": ["gguf"], "siblings": [
        {"rfilename": "Thing-Q4_K_M.gguf", "size": 4 * GIB},
        {"rfilename": "Thing-Q8_0.gguf", "size": 8 * GIB}]},
    "org/Original": {"tags": ["safetensors"], "library_name": "transformers", "siblings": [
        {"rfilename": "model.safetensors", "size": 18 * GIB}]},
}
REGISTRY = {"library/qwen3.6/manifests/35b": 23 * GIB, "library/tiny/manifests/latest": GIB,
            "someone/custom/manifests/latest": 3 * GIB}


@pytest.fixture
def world(monkeypatch):
    w = {"which": {"ollama", "hf", "omlx"}, "ran": [], "ollama": [], "served": [], "free": 200.0,
         "after_restart": []}

    def get(url, params=None, headers=None, timeout=None, **k):
        request = httpx.Request("GET", url)
        if url.startswith(pull.HF_API):
            repo = url[len(pull.HF_API) + 1:]
            if repo in HUB:
                return httpx.Response(200, json=HUB[repo], request=request)
            return httpx.Response(401, json={"error": "Repository not found"}, request=request)
        if url.startswith(pull.OLLAMA_REGISTRY):
            key = url[len(pull.OLLAMA_REGISTRY) + 1:]
            if key in REGISTRY:
                return httpx.Response(200, json={"layers": [{"size": REGISTRY[key]}]}, request=request)
            return httpx.Response(404, json={}, request=request)
        raise AssertionError(url)

    def runner(cmd):
        w["ran"].append(cmd)
        if cmd[:2] == ["ollama", "pull"]:
            w["ollama"].append({"name": cmd[2] if ":" in cmd[2] else cmd[2] + ":latest"})
        if cmd == ["omlx", "restart"]:
            w["served"] += w["after_restart"]
        return 0

    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(pull.shutil, "which", lambda exe: f"/bin/{exe}" if exe in w["which"] else None)
    monkeypatch.setattr(setup.shutil, "which", lambda exe: f"/bin/{exe}" if exe in w["which"] else None)
    monkeypatch.setattr(setup, "_apple_silicon", lambda: True)
    monkeypatch.setattr(setup, "_omlx_url", lambda: OMLX)
    monkeypatch.setattr(setup, "_wait_for", lambda url, seconds: True)
    monkeypatch.setattr(catalogue, "ollama_models_raw", lambda config: list(w["ollama"]))
    monkeypatch.setattr(local, "models_raw", lambda config: [
        {"id": f"local/omlx/{n}", "name": n, "server": "omlx", "loaded": loaded}
        for n, loaded in w["served"]])
    monkeypatch.setattr(pull, "free_gib", lambda where: w["free"])
    monkeypatch.setattr(hardware, "probe", lambda: {
        "system": "Darwin", "total_ram_gib": 36.0, "unified_memory": True, "chip": "Test"})
    w["runner"] = runner
    return w


def ui_for(world, mode="yes", answers=()):
    lines, feed = [], iter(answers)
    ui = setup.UI(mode, out=lines.append, read=lambda prompt: next(feed), runner=world["runner"])
    return ui, lines


CFG = Config(local_servers={"omlx": OMLX})


# ── what a name is ───────────────────────────────────────────────────────


def test_a_bare_name_is_an_ollama_tag(world):
    p = pull.plan("qwen3.6:35b", CFG)
    assert (p.kind, p.command, p.size_bytes) == ("ollama", ["ollama", "pull", "qwen3.6:35b"], 23 * GIB)
    assert pull.plan("ollama/tiny", CFG).command == ["ollama", "pull", "tiny"]
    assert "no model 'nothing'" in pull.plan("nothing", CFG).problem


def test_an_mlx_repo_goes_to_the_hugging_face_cache(world):
    for name in ("mlx-community/Good-9B-4bit", "hf.co/mlx-community/Good-9B-4bit",
                 "https://huggingface.co/mlx-community/Good-9B-4bit/"):
        p = pull.plan(name, CFG)
        assert p.kind == "mlx" and p.command == ["hf", "download", "mlx-community/Good-9B-4bit"]
        assert p.size_bytes == 5 * GIB + 900


def test_a_gguf_repo_is_pulled_by_ollama_from_the_hub(world):
    p = pull.plan("org/Thing-GGUF", CFG)
    assert p.command == ["ollama", "pull", "hf.co/org/Thing-GGUF:Q4_K_M"] and p.size_bytes == 4 * GIB
    assert pull.plan("org/Thing-GGUF:Q8_0", CFG).size_bytes == 8 * GIB
    assert "no Q2 build. It has: Q4_K_M, Q8_0" in pull.plan("org/Thing-GGUF:Q2", CFG).problem


def test_a_gguf_repo_without_ollama_says_how_else_to_run_it(world):
    world["which"].discard("ollama")
    p = pull.plan("org/Thing-GGUF", CFG)
    assert p.command is None and "llama-server -hf org/Thing-GGUF:Q4_K_M" in p.problem


def test_original_weights_and_unknown_repos_are_refused_with_a_reason(world):
    assert "neither an MLX nor a GGUF build" in pull.plan("org/Original", CFG).problem
    assert "not a public Hugging Face repo" in pull.plan("org/missing", CFG).problem


def test_a_name_with_a_slash_that_the_hub_lacks_may_be_an_ollama_community_model(world):
    assert pull.plan("someone/custom", CFG).command == ["ollama", "pull", "someone/custom"]


def test_an_mlx_build_is_refused_off_apple_silicon(world, monkeypatch):
    monkeypatch.setattr(setup, "_apple_silicon", lambda: False)
    assert "Apple Silicon only" in pull.plan("mlx-community/Good-9B-4bit", CFG).problem


# ── before downloading ───────────────────────────────────────────────────


def test_a_model_too_big_for_memory_is_not_downloaded_without_force(world):
    ui, lines = ui_for(world)
    assert pull.run("mlx-community/Huge-95B", CFG, ui) == 1
    assert world["ran"] == [] and "too big for this machine" in "\n".join(lines)
    assert pull.run("mlx-community/Huge-95B", CFG, ui, force=True) == 0
    assert world["ran"][0] == ["hf", "download", "mlx-community/Huge-95B"]


def test_a_full_disk_stops_it(world):
    world["free"] = 8.0
    ui, lines = ui_for(world)
    assert pull.run("mlx-community/Good-9B-4bit", CFG, ui) == 1
    assert world["ran"] == [] and "not enough disk: it is 5.0 GiB and 8.0 GiB is free" in "\n".join(lines)


def test_what_is_already_here_is_not_downloaded_again(world):
    world["ollama"].append({"name": "tiny:latest"})
    world["served"].append(("mlx-community--Good-9B-4bit", False))
    ui, lines = ui_for(world)
    assert pull.run("tiny", CFG, ui) == 0 and pull.run("mlx-community/Good-9B-4bit", CFG, ui) == 0
    assert world["ran"] == []
    assert "already here: ollama/tiny:latest" in lines[0]
    assert "already here: local/omlx/mlx-community--Good-9B-4bit" in lines[1]


def test_a_no_downloads_nothing(world):
    ui, lines = ui_for(world, mode="ask", answers=["n"])
    assert pull.run("tiny", CFG, ui) == 1 and world["ran"] == []
    assert ui.later == ["ollama pull tiny"]


# ── after downloading ────────────────────────────────────────────────────


def test_an_ollama_pull_ends_with_the_id_to_use(world):
    ui, lines = ui_for(world)
    assert pull.run("tiny", CFG, ui) == 0
    assert "ready: ollama/tiny:latest" in "\n".join(lines)


def test_omlx_is_restarted_to_list_a_new_model(world):
    world["after_restart"] = [("mlx-community--Good-9B-4bit", False)]
    ui, lines = ui_for(world)
    assert pull.run("mlx-community/Good-9B-4bit", CFG, ui) == 0
    assert world["ran"] == [["hf", "download", "mlx-community/Good-9B-4bit"], ["omlx", "restart"]]
    assert "ready: local/omlx/mlx-community--Good-9B-4bit" in "\n".join(lines)


def test_omlx_holding_a_model_is_not_restarted_on_a_default(world):
    """--yes takes defaults, and unloading the model someone is using is
    not one."""
    world["served"].append(("other-model", True))
    ui, lines = ui_for(world)
    assert pull.run("mlx-community/Good-9B-4bit", CFG, ui) == 0
    assert ["omlx", "restart"] not in world["ran"]
    assert "restarting unloads other-model" in "\n".join(lines) and ui.later == ["omlx restart"]


def test_with_no_server_declared_it_says_where_the_model_went(world):
    ui, lines = ui_for(world)
    assert pull.run("mlx-community/Good-9B-4bit", Config(), ui) == 0
    assert "no local server is set up to serve it yet" in "\n".join(lines)


# ── the command ──────────────────────────────────────────────────────────


def test_with_no_name_it_suggests_what_fits_for_the_runtimes_present(world, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_tell_daemon", lambda *a, **k: False, raising=False)
    from llm_sidecar import config as config_mod
    monkeypatch.setattr(config_mod, "load", lambda: CFG)
    assert cli.main(["pull"]) == 0
    out = capsys.readouterr().out
    assert "MLX" in out and "Ollama" in out and "llm-sidecar pull " in out
    assert "qwen3.6:35b" in out and "Qwen3.6-35B-A3B-4bit" in out


def test_without_a_terminal_and_without_yes_nothing_is_downloaded(world, monkeypatch, capsys):
    from llm_sidecar import config as config_mod
    monkeypatch.setattr(config_mod, "load", lambda: CFG)
    monkeypatch.setattr(setup.subprocess, "call", lambda cmd: world["runner"](cmd))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert cli.main(["pull", "tiny"]) == 1 and world["ran"] == []
    assert "Add --yes" in capsys.readouterr().err
    assert cli.main(["pull", "tiny", "--yes"]) == 0 and world["ran"] == [["ollama", "pull", "tiny"]]
