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
    assert body["rl"]["n_updates"] >= 0


def test_tick_reports_reward_and_rl(client):
    r = client.post("/tick")
    assert r.status_code == 200
    body = r.json()
    assert "reward" in body
    assert "rl" in body and body["rl"]["n_updates"] >= 1


def test_rl_endpoint(client):
    client.post("/tick")
    r = client.get("/rl")
    assert r.status_code == 200
    body = r.json()["rl"]
    assert body["n_updates"] >= 1
    assert "total_reward" in body and "q_table_size" in body


def test_world_lookup_endpoint(client):
    r = client.get("/world/lookup", params={"x": 100, "z": 100})
    assert r.status_code == 200
    body = r.json()
    assert "material" in body and "walkable" in body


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


def test_dashboard_serves_html(client):
    r = client.get("/dashboard")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "EVOLZERO" in r.text
    assert "thinkBox" in r.text
    assert "init3d" in r.text


def test_map_info(client, tmp_path, monkeypatch):
    monkeypatch.setenv("WORLD_NPZ_PATH", str(tmp_path / "none.npz"))
    r = client.get("/map-info")
    assert r.status_code == 200
    body = r.json()
    assert body["width"] == 1000 and body["height"] == 1000
    assert len(body["landmarks"]) >= 1
    assert "houses" in body


def test_map_png(client, tmp_path, monkeypatch):
    monkeypatch.setenv("WORLD_NPZ_PATH", str(tmp_path / "none.npz"))
    r = client.get("/map.png")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.content.startswith(b"\x89PNG\r\n\x1a\n")
