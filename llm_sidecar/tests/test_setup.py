"""`llm-sidecar setup` and `doctor`. The machine is described by a dict and
every probe reads from it: no network, nothing installed, nothing run."""

from __future__ import annotations

import os

import pytest

from llm_sidecar import hardware, setup
from llm_sidecar.config import Config
from llm_sidecar.types import Completion, NoWorkingModel, Pick, SidecarError

GIB = 1024 ** 3
OMLX = "http://127.0.0.1:8000"


@pytest.fixture
def world(monkeypatch):
    """A fresh 36 GB Mac with Homebrew and nothing else. Tests change it."""
    w = {
        "which": {"brew", "git"},          # commands on PATH
        "ollama": False,                    # Ollama answering
        "detect": [],                       # servers on the usual ports
        "servers_up": set(),                # urls answering /v1/models
        "rows": [],                         # hardware.advise
        "embed": None,                      # an embedding model id
        "service": {"installed": False, "running": False},
        "searxng": False, "claude": None, "qwen": None,
        "answers": True,                    # does a model answer the trial call
        "ran": [],                          # commands the flow ran
    }
    from llm_sidecar import claude_cli, client, code, embed, hardware, local, picker, searxng_native, service

    monkeypatch.setattr(setup.shutil, "which", lambda name: f"/bin/{name}" if name in w["which"] else None)
    monkeypatch.setattr(setup.platform, "system", lambda: "Darwin")   # also on Windows CI
    monkeypatch.setattr(setup, "_apple_silicon", lambda: True)
    monkeypatch.setattr(setup, "_omlx_fits", lambda: w.get("omlx_fits", False))
    monkeypatch.setattr(setup, "_ollama_running", lambda cfg: w["ollama"])
    monkeypatch.setattr(setup, "_wait_ollama", lambda cfg, seconds=20: w["ollama"])
    monkeypatch.setattr(setup, "_omlx_url", lambda: OMLX)
    monkeypatch.setattr(setup, "_wait_for", lambda url, seconds: url in w["servers_up"])
    monkeypatch.setattr(hardware, "probe", lambda: {"system": "Darwin", "chip": "Apple M3 Max",
                                                    "total_ram_gib": 36.0, "unified_memory": True})
    monkeypatch.setattr(hardware, "advise", lambda cfg, context_tokens=8000: list(w["rows"]))
    monkeypatch.setattr(local, "detect", lambda cfg=None, timeout=0.6: [
        {**d, "configured": d["url"] in {s.url for s in local.servers(cfg)}} for d in w["detect"]])
    monkeypatch.setattr(local, "listing", lambda srv, timeout=2.0: (
        [{"name": "m", "kind": "chat", "loaded": False, "size_bytes": 0, "size_estimated": True,
          "context_length": 0}] if srv.url in w["servers_up"] else None))

    def pick_model(cfg, allow_chat_model=False):
        if w["embed"]:
            return w["embed"], True
        raise SidecarError("No embedding model installed.")
    monkeypatch.setattr(embed, "pick_model", pick_model)
    monkeypatch.setattr(service, "status", lambda: dict(w["service"]))
    monkeypatch.setattr(searxng_native, "installed", lambda: w["searxng"])
    monkeypatch.setattr(claude_cli, "binary", lambda cfg: w["claude"])
    monkeypatch.setattr(code, "qwen_binary", lambda: w["qwen"])

    def pick(cfg, budget=None, tier=None, **k):
        if not w["answers"]:
            raise NoWorkingModel("No candidates for budget 'free'.")
        return Pick("ollama/qwen3.6:35b", "qwen3.6:35b (local)")
    monkeypatch.setattr(picker, "pick", pick)
    monkeypatch.setattr(client, "complete", lambda messages, model, cfg, **k: Completion("ready", model))
    return w


def make_ui(world, mode="ask", answers=()):
    """A UI whose person gives `answers` in order, and fails the test if
    asked more questions than that."""
    lines, queue = [], list(answers)

    def read(prompt):
        lines.append(prompt)
        if not queue:
            raise AssertionError(f"asked an unexpected question: {prompt}")
        return queue.pop(0)

    def runner(cmd):
        world["ran"].append(" ".join(cmd))
        if cmd[:3] == ["brew", "services", "start"] or cmd[:2] == ["ollama", "pull"]:
            world["ollama"] = True
        if cmd == ["omlx", "start"]:
            world["servers_up"].add(OMLX)
        return 0

    ui = setup.UI(mode, out=lines.append, read=read, secret=lambda p: "sk-or-secret", runner=runner)
    return ui, lines


def row(mid, gib, verdict="fits"):
    return {"id": mid, "name": mid.split("/")[-1], "size_gib": gib, "needs_gib": gib + 1, "verdict": verdict}


# ── doctor ───────────────────────────────────────────────────────────────


def test_doctor_asks_nothing_runs_nothing_and_says_how_to_fix_it(world):
    world["answers"] = False
    ui, lines = make_ui(world, "check")
    assert setup.run(ui=ui, cfg=Config()) == 1
    text = "\n".join(lines)
    assert world["ran"] == []
    assert "nothing here can run a model yet" in text
    assert "brew install ollama && brew services start ollama" in text
    assert "llm-sidecar service install" in text and "Not set up" in text


def test_doctor_on_a_working_machine_is_quiet_and_exits_zero(world, monkeypatch):
    from llm_sidecar import config as config_mod
    world.update(ollama=True, rows=[row("ollama/qwen3.6:35b", 23.0, "tight")],
                 embed="ollama/nomic-embed-text", qwen="/bin/qwen", searxng=True,
                 service={"installed": True, "running": True})
    saved = []
    monkeypatch.setattr(config_mod, "save", lambda *a, **k: saved.append(1))
    ui, lines = make_ui(world, "check")
    assert setup.run(ui=ui, cfg=Config(openrouter_api_key="sk-or-abcd1234")) == 0
    text = "\n".join(lines)
    assert "✗" not in text and "abcd1234"[:4] not in text.replace("…1234", "")
    assert "answered in" in text and saved == []          # a check changes nothing


def test_with_no_terminal_setup_reports_instead_of_waiting(world, monkeypatch, capsys):
    monkeypatch.setattr(setup.sys.stdin, "isatty", lambda: False, raising=False)
    monkeypatch.setattr("builtins.input", lambda p="": (_ for _ in ()).throw(AssertionError("asked")))
    assert setup.run("ask", cfg=Config()) == 0
    assert "— check" in capsys.readouterr().out


# ── the questions ────────────────────────────────────────────────────────


def test_a_found_server_is_added_only_on_a_yes_and_saved(world):
    from llm_sidecar import config as config_mod
    world["detect"] = [{"name": "omlx", "url": OMLX, "models": ["a", "b"]}]
    world["servers_up"].add(OMLX)
    world["rows"] = [row("local/omlx/Qwen3.6-35B-A3B-4bit", 19.0)]
    world["embed"] = "local/omlx/embeddinggemma"
    #         use omlx, key, searxng, qwen, code model, service
    ui, lines = make_ui(world, answers=["", "n", "n", "n", "", "n"])
    cfg = Config()
    assert setup.run(ui=ui, cfg=cfg) == 0
    assert cfg.local_servers == {"omlx": OMLX}
    assert config_mod.load().local_servers == {"omlx": OMLX}
    assert cfg.code_model == "local/omlx/Qwen3.6-35B-A3B-4bit"
    assert world["ran"] == []                               # nothing installed, nothing downloaded


def test_a_declined_server_is_not_added_and_not_asked_about_twice(world):
    world["which"].add("omlx")
    world["detect"] = [{"name": "omlx", "url": OMLX, "models": ["a"]}]
    world["servers_up"].add(OMLX)
    ui, lines = make_ui(world, answers=["n", "n", "n", "n", "n", "n"])
    cfg = Config()
    setup.step_runtime(ui, cfg)
    assert cfg.local_servers == {}
    assert sum("Use it" in line for line in lines) == 1
    assert f"llm-sidecar local add omlx {OMLX}" in ui.later


def test_omlx_installed_but_stopped_is_started_and_added(world):
    world["which"].add("omlx")
    ui, lines = make_ui(world, answers=[""])
    cfg = Config()
    setup.step_runtime(ui, cfg)
    assert world["ran"] == ["omlx start"] and cfg.local_servers == {"omlx": OMLX}


def test_nothing_installed_offers_ollama_then_a_model_that_fits(world):
    ui, lines = make_ui(world, answers=["", ""])
    cfg = Config()
    setup.step_runtime(ui, cfg)
    assert world["ran"] == ["brew install ollama", "brew services start ollama"]
    setup.step_models(ui, cfg, {"total_ram_gib": 36.0})
    # 36 GB: the 23 GB default is tight, and still the largest that runs.
    assert world["ran"][-1] == "ollama pull qwen3.6:35b"


def test_a_small_machine_is_offered_a_small_model(world):
    world["ollama"] = True
    ui, lines = make_ui(world, answers=["n"])
    setup.step_models(ui, Config(), {"total_ram_gib": 8.0})
    assert "ollama pull qwen3.5:4b" in ui.later and world["ran"] == []


@pytest.mark.parametrize("ram, pick", [
    (8, "Qwen3.5-4B"), (16, "Qwen3.5-9B"), (24, "gemma-4-26b"), (36, "Qwen3.6-35B"), (64, "Qwen3.6-35B")])
def test_the_mlx_model_offered_first_is_the_quick_one_for_that_memory(ram, pick):
    rows = [{"name": n, "size_gib": g, "why": w, **hardware.assess(int(g * hardware.GIB), {"total_ram_gib": float(ram)})}
            for n, g, w in setup.MLX_SUGGESTIONS]
    assert pick in setup._pick_suggestion(rows)["name"]


def test_a_server_with_no_model_is_offered_an_mlx_build(world):
    world["which"].add("hf")
    world["servers_up"].add(OMLX)
    cfg = Config(local_servers={"omlx": OMLX})
    ui, lines = make_ui(world, answers=[""])
    # listing() in this world reports one sizeless model, which counts as
    # usable; an empty advisor is the "nothing installed" case.
    setup.step_models(ui, cfg, {"total_ram_gib": 36.0})
    assert world["ran"] == ["hf download mlx-community/Qwen3.6-35B-A3B-4bit"]
    assert any("after a restart" in line for line in lines)


def test_without_an_hf_command_pipx_fetches_the_model(world):
    world["which"].add("pipx")
    assert setup._hf_download("org/m") == ["pipx", "run", "--spec", "huggingface_hub", "hf", "download", "org/m"]
    world["which"].discard("pipx")
    assert setup._hf_download("org/m") is None


def test_models_that_are_installed_are_listed_and_nothing_is_offered(world):
    world["rows"] = [row("ollama/big:70b", 40.0, "too_big"), row("ollama/ok:9b", 6.0)]
    ui, lines = make_ui(world)
    assert len(setup.step_models(ui, Config(), {"total_ram_gib": 36.0})) == 2
    assert ui.problems == 0 and any("too big for this machine" in line for line in lines)


def test_embeddings_are_offered_for_whichever_runtime_is_there(world):
    world["ollama"] = True
    ui, _ = make_ui(world, answers=[""])
    setup.step_embeddings(ui, Config())
    assert world["ran"] == ["ollama pull nomic-embed-text"]

    world.update(ollama=False, ran=[])
    world["which"].add("hf")
    world["servers_up"].add(OMLX)
    ui, _ = make_ui(world, answers=[""])
    setup.step_embeddings(ui, Config(local_servers={"omlx": OMLX}))
    assert world["ran"] == ["hf download mlx-community/embeddinggemma-300m-4bit"]


def test_the_key_is_typed_unseen_saved_and_never_printed(world):
    from llm_sidecar import config as config_mod
    world.update(ollama=True, rows=[row("ollama/qwen3.6:35b", 23.0)], embed="ollama/e",
                 qwen="/bin/qwen", service={"installed": True, "running": True})
    ui, lines = make_ui(world, answers=["y", "n"])          # key yes; searxng no
    cfg = Config()
    assert setup.run(ui=ui, cfg=cfg) == 0
    assert cfg.openrouter_api_key == "sk-or-secret"
    assert config_mod.load().openrouter_api_key == "sk-or-secret"
    assert os.name == "nt" or config_mod.CONFIG_FILE.stat().st_mode & 0o077 == 0  # no POSIX modes on Windows
    assert "sk-or-secret" not in "\n".join(lines)


def test_things_that_spend_or_install_default_to_no(world):
    """--yes takes the defaults: it starts the service and fetches a missing
    model, and does not switch on a subscription or install extra software."""
    world.update(ollama=True, rows=[row("ollama/qwen3.6:35b", 23.0)], claude="/bin/claude")
    ui, lines = make_ui(world, "yes")
    cfg = Config()
    setup.run(ui=ui, cfg=cfg)
    assert cfg.claude_cli_enabled is False and cfg.openrouter_api_key is None
    assert not any("searxng" in c or "qwen-code" in c for c in world["ran"])
    assert "ollama pull nomic-embed-text" in world["ran"]
    assert any(c.endswith("service install") for c in world["ran"])
    assert "llm-sidecar config claude-cli on" in ui.later


def test_code_prefers_a_fast_model_that_fits_over_a_bigger_dense_one(world):
    rows = [row("local/omlx/Qwen3.8-27B-4bit", 15.0), row("local/omlx/Qwen3.6-35B-A3B-4bit", 19.0),
            row("ollama/dense:40b", 24.0, "tight"), row("ollama/llama3.2:3b", 2.0)]
    assert setup._best_for_code(rows) == "local/omlx/Qwen3.6-35B-A3B-4bit"
    assert setup._best_for_code([row("ollama/llama3.2:3b", 2.0)]) is None
    assert setup._best_for_code([row("ollama/dense:40b", 24.0, "tight")]) == "ollama/dense:40b"


def test_code_keeps_a_model_that_is_already_installed(world):
    world["qwen"] = "/bin/qwen"
    ui, lines = make_ui(world)
    cfg = Config()
    setup.step_code(ui, cfg, [row("ollama/qwen3.6:35b", 23.0), row("ollama/other:20b", 12.0)])
    assert cfg.code_model == "qwen3.6:35b" and any("it will use qwen3.6:35b" in line for line in lines)


def test_an_ollama_model_chosen_for_code_loses_its_prefix(world):
    world["qwen"] = "/bin/qwen"
    ui, _ = make_ui(world, answers=[""])
    cfg = Config()
    setup.step_code(ui, cfg, [row("ollama/qwen3.6:27b", 18.0)])
    assert cfg.code_model == "qwen3.6:27b"                  # code.py takes Ollama names bare


def test_a_failed_trial_call_is_the_exit_code(world):
    world.update(ollama=True, rows=[row("ollama/x:9b", 6.0)], answers=False)
    ui, lines = make_ui(world, "check")
    assert setup.run(ui=ui, cfg=Config()) == 1
    assert any("no model answered" in line for line in lines)


def test_the_cli_reaches_both_commands(world, monkeypatch):
    from llm_sidecar import cli
    seen = []
    monkeypatch.setattr(setup, "run", lambda mode="ask", **k: seen.append(mode) or 0)
    assert cli.main(["doctor"]) == 0 and cli.main(["setup", "--yes"]) == 0
    assert cli.main(["setup", "--check"]) == 0 and cli.main(["setup"]) == 0
    assert seen == ["check", "yes", "check", "ask"]


def test_omlx_that_is_installed_is_not_followed_by_an_offer_to_install_ollama(world):
    world["which"].add("omlx")
    ui, lines = make_ui(world, answers=["n"])
    setup.step_runtime(ui, Config())
    text = "\n".join(lines)
    assert "brew install ollama" not in text and "Start it, then: llm-sidecar setup" in text
    assert "at each login" in text                         # what a yes would have done


def test_a_mac_that_can_run_omlx_is_offered_the_choice(world):
    world["omlx_fits"] = True
    world["servers_up"].add(OMLX)
    ui, lines = make_ui(world, answers=["2", "y"])
    cfg = Config()
    setup.step_runtime(ui, cfg)
    assert world["ran"] == ["brew tap jundot/omlx https://github.com/jundot/omlx",
                            "brew install jundot/omlx/omlx", "omlx start"]
    assert cfg.local_servers == {"omlx": OMLX}


def test_ollama_stays_the_default_choice(world):
    world["omlx_fits"] = True
    ui, lines = make_ui(world, answers=["", ""])
    setup.step_runtime(ui, Config())
    assert world["ran"] == ["brew install ollama", "brew services start ollama"]


def test_running_both_is_warned_about(world):
    world["ollama"] = True
    world["servers_up"].add(OMLX)
    ui, lines = make_ui(world, answers=[])
    setup.step_runtime(ui, Config(local_servers={"omlx": OMLX}))
    assert any("both running" in line for line in lines)
