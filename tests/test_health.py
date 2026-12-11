from fastapi.testclient import TestClient

from app import main

client = TestClient(main.app)


def test_health_ok(monkeypatch) -> None:
    monkeypatch.setattr(main, "check_postgres", lambda: "connected")
    monkeypatch.setattr(main, "check_qdrant", lambda: "connected")

    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "postgres": "connected",
        "qdrant": "connected",
    }


def test_health_degraded_when_db_down(monkeypatch) -> None:
    def fail_db() -> str:
        raise ConnectionError("DB unreachable")

    monkeypatch.setattr(main, "check_postgres", fail_db)
    monkeypatch.setattr(main, "check_qdrant", lambda: "conected")

    response = client.get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"

    assert "ConnectionError" in response.json()["postgres"]
