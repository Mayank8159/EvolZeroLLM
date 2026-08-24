import os

import pytest
from fastapi.testclient import TestClient

from app.mind import runtime


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db = tmp_path / "api_state.db"
    monkeypatch.setenv("STATE_BACKEND", "local")
    monkeypatch.setenv("STATE_PATH", str(db))
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    runtime.reset_default_engine()
    from app.main import app

    with TestClient(app) as c:
        yield c
    runtime.reset_default_engine()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["provider"] == "mock"


def test_state(client):
    r = client.get("/state")
    assert r.status_code == 200
    body = r.json()
    assert body["name"] == "Aria"
    assert set(body["needs"]) == {"hunger", "energy", "social"}
    assert "mood" in body["emotion"]


def test_tick_then_memories(client):
    r = client.post("/tick")
    assert r.status_code == 200
    body = r.json()
    assert body["tick"] == 1
    assert "thought" in body and "action" in body

    r = client.get("/memories")
    assert r.status_code == 200
    assert len(r.json()["memories"]) >= 1


def test_chat_roundtrip(client):
    r = client.post("/chat", json={"text": "hello friend, you look great today"})
    assert r.status_code == 200
    body = r.json()
    assert body["reply"]
    assert body["sentiment_events"] == ["kind_words"]
    assert "mood" in body["emotion"]


def test_reset(client):
    client.post("/tick")
    r = client.post("/reset")
    assert r.status_code == 200
    assert r.json()["tick"] == 0


def test_chat_empty_rejected(client):
    r = client.post("/chat", json={"text": "   "})
    assert r.status_code == 422
