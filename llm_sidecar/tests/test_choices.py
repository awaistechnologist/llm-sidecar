"""local, local-alt, local-code, budgets beside pins, and error codes."""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from llm_sidecar import Sidecar, catalogue, choices, client, daemon, local, picker, private
from llm_sidecar.config import Config
from llm_sidecar.types import Completion, ModelInfo, Pick, SidecarError

BIG = "local/omlx/mlx-community--Qwen3.6-35B-A3B-4bit"
CODE = "local/omlx/mlx-community--Qwen4-35B-A3B-oQ4e-mtp"
SAME = "ollama/qwen3.6:35b"
OTHER = "ollama/gemma3:27b"


def model(mid, size):
    return ModelInfo(id=mid, name=mid, size_bytes=size)


@pytest.fixture
def machine(monkeypatch):
    """What is installed here; a test may change the lists."""
    found = {"ollama": [model(SAME, 23), model(OTHER, 17)],
             "omlx": [model(BIG, 22), model(CODE, 21)]}
    monkeypatch.setattr(catalogue, "ollama_models", lambda config: found["ollama"])
    monkeypatch.setattr(catalogue, "openrouter_models", lambda *a, **k: [])
    monkeypatch.setattr(local, "models", lambda config: found["omlx"])
    monkeypatch.setattr(private, "why_not",
                        lambda m, config: None if local.is_local(m) else "it is a cloud model")
    return found


def config(**kw):
    kw.setdefault("models", {t: BIG for t in ("fast", "balanced", "powerful")})
    kw.setdefault("code_model", CODE)
    return Config(openrouter_api_key="sk-or-test", **kw)


def answers(monkeypatch, failing=()):
    """Stand in for the model call; returns the ids that were asked."""
    asked = []

    def fake(msgs, mid, cfg, **kw):
        asked.append(mid)
        if mid in failing:
            raise client.UpstreamError(f"{mid}: does not fit under the memory ceiling", status=507)
        return Completion(text="ok", model=mid)

    monkeypatch.setattr(client, "complete", fake)
    return asked


def test_each_name(machine):
    assert choices.resolve("local", config()) == BIG
    assert choices.resolve("local-code", config()) == CODE
    # Another family beats sharing a runtime: an independent second opinion.
    assert choices.resolve("local-alt", config()) == OTHER


def test_local_alt_is_never_the_same_weights(machine):
    machine["omlx"] = [model(BIG, 22)]
    machine["ollama"] = [model(SAME, 23)]
    with pytest.raises(SidecarError, match="only one"):
        choices.resolve("local-alt", config())
    with pytest.raises(SidecarError, match="same model"):
        choices.resolve("local-alt", config(local_alt_model=SAME))


def test_local_alt_can_be_chosen(machine):
    assert choices.resolve("local-alt", config(local_alt_model=CODE)) == CODE
    with pytest.raises(SidecarError):
        choices.resolve("local-alt", config(local_alt_model="openai/gpt-5"))


def test_local_is_not_swapped_unless_asked(machine, monkeypatch):
    asked = answers(monkeypatch, failing={BIG})
    with pytest.raises(client.UpstreamError):
        Sidecar(config()).complete("hi", model="local", temperature=0.7)
    assert asked == [BIG]


def test_fallback_stays_on_this_machine(machine, monkeypatch):
    asked = answers(monkeypatch, failing={BIG})
    done = Sidecar(config()).complete("hi", model="local", fallback=True, temperature=0.7)
    assert asked == [BIG, OTHER] and done.model == OTHER


def test_local_alt_never_falls_back(machine, monkeypatch):
    asked = answers(monkeypatch, failing={OTHER})
    with pytest.raises(client.UpstreamError):
        Sidecar(config()).complete("hi", model="local-alt", fallback=True, temperature=0.7)
    assert asked == [OTHER]


def test_an_exact_name_is_never_swapped(machine, monkeypatch):
    asked = answers(monkeypatch, failing={BIG})
    with pytest.raises(client.UpstreamError):
        Sidecar(config()).complete("hi", model=BIG, fallback=True, temperature=0.7)
    assert asked == [BIG]


def test_a_named_budget_passes_over_a_local_pin(machine, monkeypatch):
    seen = []

    def pick(cfg, budget, exclude=None, **kw):
        seen.append((budget, set(exclude or ())))
        return Pick(model_id="vendor/model", model_name="m")

    monkeypatch.setattr(picker, "pick", pick)
    sidecar = Sidecar(config())
    assert sidecar.model_for("balanced") == BIG          # nothing named: the pin
    assert sidecar.model_for("balanced", "free") == "vendor/model"
    assert {BIG, CODE, SAME, OTHER} <= seen[-1][1]       # free means cloud
    sidecar.model_for("balanced", "free", fallback=True)
    assert not seen[-1][1]


def test_without_a_cloud_key_a_budget_stays_local(machine):
    cfg = config()
    cfg.openrouter_api_key = None
    assert Sidecar(cfg).model_for("balanced", "free") == BIG


def served(**kw):
    return TestClient(daemon.create_app(config(**kw)), base_url="http://localhost")


def post(app, **body):
    return app.post("/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "x"}], **body})


def test_the_daemon_keeps_local_names_on_this_machine(machine, monkeypatch):
    answers(monkeypatch)
    r = post(served(), model="local-alt").json()
    assert r["model"] == OTHER and r["x_sidecar"]["local_only"]


def test_a_full_machine_says_no_room_not_busy(machine, monkeypatch):
    answers(monkeypatch, failing={BIG})
    r = post(served(), model="local")
    assert r.status_code == 507
    assert r.headers["x-sidecar-error"] == "no_room" and "retry-after" not in r.headers
    assert "fallback" in r.json()["detail"] and "local-alt" in r.json()["detail"]


def test_a_busy_queue_still_says_busy(machine, monkeypatch):
    def refuse(*a, **k):
        raise client.UpstreamError("queue full", status=429)

    monkeypatch.setattr(client, "complete", refuse)
    r = post(served(), model="local")
    assert r.status_code == 503
    assert r.headers["x-sidecar-error"] == "busy" and r.headers["retry-after"]


def test_error_text_is_cut_at_a_word():
    from llm_sidecar.types import shorten
    said = "Model does not fit. Close other apps to free RAM (macOS and other apps leave oMLX 17.28GB of the 33.00GB static)"
    out = shorten(said, 100)
    assert out.endswith("…") and len(out) <= 101
    assert out[:-1] in said and not out[:-1].endswith(("33.00GB st", "GB sta"))
    assert shorten("short", 100) == "short"


def test_a_stream_reports_its_error_and_falls_back(machine, monkeypatch):
    async def stream(msgs, mid, cfg, **kw):
        if mid == BIG:
            raise client.UpstreamError("no room", status=507)
        yield {"type": "token", "text": "ok"}

    monkeypatch.setattr(client, "stream", stream)
    app = served()
    assert '"code": "no_room"' in post(app, model="local", stream=True).text
    text = post(app, model="local", stream=True, fallback=True).text
    assert "ok" in text and OTHER in text and "llm-sidecar error" not in text


def test_the_listing_says_what_the_names_mean(machine):
    listed = {m["id"]: m for m in served().get("/v1/models").json()["data"]}
    assert listed["local"]["resolves_to"] == BIG
    assert listed["local-code"]["resolves_to"] == CODE


def test_search_can_leave_sites_out(monkeypatch):
    from llm_sidecar import search
    from llm_sidecar.types import SearchResult
    hits = [SearchResult(title=u, url=u, snippet="") for u in (
        "https://www.snopes.com/a", "https://notsnopes.com/b", "https://example.org/c")]
    monkeypatch.setattr(search, "search", lambda *a, **k: hits)
    got = Sidecar(config()).search("q", exclude_domains=["snopes.com"])
    assert [r.url for r in got] == ["https://notsnopes.com/b", "https://example.org/c"]


def test_a_memory_guard_400_is_no_room_and_says_why(machine, monkeypatch):
    def refuse(*a, **k):
        request = httpx.Request("POST", "http://127.0.0.1:8000/v1/chat/completions")
        response = httpx.Response(400, request=request, json={
            "error": {"message": "oMLX prefill memory guard rejected this prompt"}})
        response.raise_for_status()

    monkeypatch.setattr(client, "complete", refuse)
    r = post(served(), model="local")
    assert r.status_code == 507 and r.headers["x-sidecar-error"] == "no_room"
    assert "memory guard" in r.json()["detail"]


def test_local_alt_in_ollama_is_released_when_local_is_elsewhere(machine, monkeypatch):
    answers(monkeypatch)
    released = []
    monkeypatch.setattr(httpx, "post", lambda url, **kw: released.append(kw["json"]))
    monkeypatch.setattr(httpx, "get", lambda url, **kw: httpx.Response(200, json={"models": []}))
    sidecar = Sidecar(config())
    sidecar.complete("hi", model="local", temperature=0.7)
    assert not released
    sidecar.complete("hi", model="local-alt", temperature=0.7)
    assert released == [{"model": "gemma3:27b", "keep_alive": 0}]


def test_a_pin_is_kept_when_its_server_is_slow_to_answer(machine, monkeypatch):
    """Dropping it here once handed `local` to a different model."""
    monkeypatch.setattr(private, "why_not", lambda m, c: "did not answer" if m == BIG else None)
    assert choices.resolve("local", config()) == BIG
    assert choices.resolve("local-code", config()) == CODE
