"""An idle image model giving way to a language model (config images_yield)."""

from __future__ import annotations

import asyncio
import sys

import httpx
import pytest

from llm_sidecar import client
from llm_sidecar.config import Config
from llm_sidecar.images import engine

MODEL = "local/omlx/some-model"
ASK = [{"role": "user", "content": "hi"}]


@pytest.fixture
def omlx(monkeypatch):
    """A server that refuses for memory while the image model is loaded."""
    asked = []
    held = engine._Resident()
    held.model, held.key = object(), "z-image-turbo"
    monkeypatch.setattr(engine, "RESIDENT", held)
    monkeypatch.setattr(engine, "_mx", lambda: None)
    monkeypatch.setitem(sys.modules, "llm_sidecar.images.engine", engine)
    monkeypatch.setattr(client, "IMAGES_SETTLE_S", 0)
    monkeypatch.setattr(client, "_route", lambda m, c: ("http://127.0.0.1:8000/v1/chat/completions", "some-model", {}))
    monkeypatch.setattr(client, "_no_think", lambda *a, **k: {})

    def post(url, json=None, headers=None, timeout=None, **kw):
        asked.append(json)
        req = httpx.Request("POST", url)
        if held.model is not None:
            return httpx.Response(507, json={"detail": "does not fit"}, request=req)
        return httpx.Response(200, request=req, json={
            "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}], "usage": {}})

    monkeypatch.setattr(httpx, "post", post)
    return held, asked


def config(**kw):
    return Config(local_servers={"omlx": "http://127.0.0.1:8000"}, cache_enabled=False,
                  ledger_enabled=False, retry_delays=(), **kw)


def test_off_by_default_and_nothing_is_dropped(omlx):
    held, asked = omlx
    assert Config().images_yield is False
    with pytest.raises(Exception):
        client.complete(ASK, MODEL, config())
    assert held.model is not None and len(asked) == 1


def test_the_image_model_gives_way_and_the_call_is_made_again(omlx):
    held, asked = omlx
    done = client.complete(ASK, MODEL, config(images_yield=True))
    assert done.text == "OK" and held.model is None and len(asked) == 2


def test_a_picture_being_drawn_is_left_alone(omlx):
    held, asked = omlx
    held.in_use = 1
    with pytest.raises(Exception):
        client.complete(ASK, MODEL, config(images_yield=True))
    assert held.model is not None and len(asked) == 1


def test_another_kind_of_failure_keeps_the_model(omlx, monkeypatch):
    held, _ = omlx
    monkeypatch.setattr(httpx, "post", lambda url, **kw: httpx.Response(
        400, json={"detail": "bad request"}, request=httpx.Request("POST", url)))
    with pytest.raises(Exception):
        client.complete(ASK, MODEL, config(images_yield=True))
    assert held.model is not None


def test_a_stream_gives_way_too(omlx, monkeypatch):
    held, _ = omlx
    real = httpx.AsyncClient

    def handle(request):
        if held.model is not None:
            return httpx.Response(507, json={"detail": "does not fit"})
        return httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"OK"}}]}\n\ndata: [DONE]\n\n')

    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: real(transport=httpx.MockTransport(handle)))

    async def run():
        return [e async for e in client.stream(ASK, MODEL, config(images_yield=True))]

    events = asyncio.run(run())
    assert held.model is None and any(e.get("text") == "OK" for e in events)
