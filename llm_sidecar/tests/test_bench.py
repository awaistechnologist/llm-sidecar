"""llm-sidecar bench. The models are fakes with a clock, so the arithmetic
is checked and nothing is timed for real."""

from __future__ import annotations

import json

import pytest

from llm_sidecar import bench, catalogue, cli, client, hardware, local, picker
from llm_sidecar.config import Config
from llm_sidecar.types import Completion, ModelInfo, Usage

GIB = 1024 ** 3


class Clock:
    def __init__(self):
        self.now = 100.0

    def perf_counter(self):
        return self.now


@pytest.fixture
def model(monkeypatch):
    """A model that takes 12 s to load, 0.5 s to its first token (2 s for
    the long prompt), writes 50 tokens a second and passes every check."""
    clock = Clock()
    state = {"loaded": False, "unloaded": [], "tools": True, "calls": 0}
    monkeypatch.setattr(bench.time, "perf_counter", clock.perf_counter)

    def complete(messages, model, config, response_format=None, extra=None, **k):
        state["calls"] += 1
        if model.endswith("broken"):
            raise RuntimeError("does not fit")
        if not state["loaded"]:
            clock.now += 12.0
            state["loaded"] = True
        if extra and extra.get("tools"):
            calls = [{"id": "c1", "type": "function", "function": {
                "name": "get_weather", "arguments": '{"city": "Lahore"}'}}] if state["tools"] else []
            return Completion(text="" if calls else "It is sunny.", model=model, tool_calls=calls)
        if response_format:
            return Completion(text='{"name": "Eiffel Tower", "year": 1889}', model=model)
        return Completion(text="391" if "17 * 23" in messages[0]["content"] else "OK", model=model)

    async def stream(messages, model, config, max_tokens=0, **k):
        long_prompt = len(messages[0]["content"]) > 2000
        clock.now += 2.0 if long_prompt else 0.5
        tokens = 2 if long_prompt else 101
        for _ in range(tokens):
            yield {"type": "token", "text": "x"}
            clock.now += 0.02
        clock.now -= 0.02                      # no wait after the last token
        yield {"type": "usage", "usage": Usage(2000 if long_prompt else 30, tokens, 0)}

    monkeypatch.setattr(client, "complete", complete)
    monkeypatch.setattr(client, "stream", stream)
    monkeypatch.setattr(bench, "_is_loaded", lambda m, c: state["loaded"])
    monkeypatch.setattr(bench, "_unload", lambda m, c: state["unloaded"].append(m))
    return state


def test_one_model_is_timed_checked_saved_and_unloaded(model):
    row = bench.run_one("local/omlx/q", Config())
    assert row["load_s"] == 12.0 and row["first_s"] == 0.5
    assert row["tok_s"] == 50.0 and row["prompt_tok_s"] == 1000
    assert row["checks"] == {"answer": True, "json": True, "tools": True}
    assert bench.results()["local/omlx/q"]["tok_s"] == 50.0
    assert model["unloaded"] == ["local/omlx/q"]          # it was cold: put the memory back


def test_a_model_already_in_memory_has_no_load_time_and_is_left_loaded(model):
    model["loaded"] = True
    row = bench.run_one("local/omlx/q", Config())
    assert row["load_s"] is None and model["unloaded"] == []


def test_quick_measures_speed_only_and_keeps_earlier_checks(model):
    bench.run_one("local/omlx/q", Config())
    calls = model["calls"]
    row = bench.run_one("local/omlx/q", Config(), quick=True)
    assert model["calls"] == calls + 1                    # the warm-up, no checks
    assert row["checks"]["tools"] is True and row["prompt_tok_s"] == 1000


def test_a_model_that_cannot_run_is_reported_and_not_saved(model):
    row = bench.run_one("local/omlx/broken", Config())
    assert "does not fit" in row["error"] and bench.results() == {}


def test_a_model_that_answers_in_prose_fails_the_tools_check(model):
    model["tools"] = False
    assert bench.run_one("local/omlx/q", Config())["checks"]["tools"] is False
    assert bench.fails_tools("local/omlx/q") and not bench.fails_tools("local/omlx/never-run")


def test_by_default_the_models_that_fit_are_benchmarked(monkeypatch):
    monkeypatch.setattr(hardware, "advise", lambda config: [
        {"id": "local/omlx/a", "verdict": "fits"}, {"id": "ollama/b", "verdict": "tight"},
        {"id": "local/omlx/huge", "verdict": "too_big"},
        {"id": "ollama/nomic-embed-text", "verdict": "fits"}])
    assert bench.targets(Config()) == ["local/omlx/a", "ollama/b"]
    assert bench.targets(Config(), everything=True) == ["local/omlx/a", "ollama/b", "local/omlx/huge"]
    assert bench.targets(Config(), ["x/y"]) == ["x/y"]


# ── what the picker does with it ─────────────────────────────────────────


def _models():
    return [ModelInfo("local/omlx/dense-27B-4bit", "d", size_bytes=16 * GIB),
            ModelInfo("local/omlx/mystery-moe", "m", size_bytes=21 * GIB),
            ModelInfo("ollama/small:3b", "s", size_bytes=2 * GIB)]


def test_fast_goes_by_size_until_something_is_measured():
    assert picker._local_for_tier(_models(), "fast")[0] == "ollama/small:3b"
    assert picker._local_for_tier(_models(), "powerful")[0] == "local/omlx/mystery-moe"


def test_fast_goes_by_measured_speed_and_places_the_unmeasured_among_them():
    """Nothing in `mystery-moe` says it is quick. Measured, it is the
    quickest; the unmeasured 2 GiB model is estimated from the dense one."""
    bench.save("local/omlx/dense-27B-4bit", {"tok_s": 17.0})
    bench.save("local/omlx/mystery-moe", {"tok_s": 85.0})
    order = picker._local_for_tier(_models(), "fast")
    assert order[-1] == "local/omlx/dense-27B-4bit"
    assert set(order[:2]) == {"local/omlx/mystery-moe", "ollama/small:3b"}
    assert picker._local_for_tier(_models(), "powerful")[0] == "local/omlx/mystery-moe"


def test_a_request_with_tools_skips_a_local_model_that_failed_the_check(monkeypatch):
    monkeypatch.setattr(catalogue, "openrouter_models", lambda config, force_refresh=False: [])
    monkeypatch.setattr(catalogue, "ollama_models", lambda config: [])
    monkeypatch.setattr(local, "models", lambda config: _models())
    bench.save("local/omlx/mystery-moe", {"tok_s": 85.0, "checks": {"tools": False}})
    assert "local/omlx/mystery-moe" in picker.candidates(Config(), "free")
    assert "local/omlx/mystery-moe" not in picker.candidates(Config(), "free", tools=True)


# ── the command ──────────────────────────────────────────────────────────


def test_the_command_prints_a_table_and_show_reads_it_back(model, monkeypatch, capsys):
    monkeypatch.setattr(hardware, "advise", lambda config: [
        {"id": "local/omlx/q", "verdict": "fits"}, {"id": "local/omlx/broken", "verdict": "fits"}])
    assert cli.main(["bench"]) == 0
    out = capsys.readouterr().out
    assert "50 tok/s" in out and "1000 tok/s" in out and "tools ✓" in out
    assert "local/omlx/broken" in out and "failed: RuntimeError: does not fit" in out
    assert cli.main(["bench", "--show", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["local/omlx/q"]["tok_s"] == 50.0


def test_show_with_nothing_measured_says_what_to_run(capsys):
    assert cli.main(["bench", "--show"]) == 1
    assert "llm-sidecar bench" in capsys.readouterr().out
