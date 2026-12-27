from fastapi.testclient import TestClient

from rizqen_ai.main import app
from rizqen_ai import provider


client = TestClient(app)


def test_root_identifies_service():
    response = client.get("/")
    assert response.status_code == 200
    assert "RIZQEN AI" in response.text\n    assert "chatForm" in response.text


def test_health_reports_service():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_models_empty_when_provider_missing(monkeypatch):
    monkeypatch.setattr("rizqen_ai.main.settings", type("TestSettings", (), {"provider_configured": False})())
    response = client.get("/v1/models")
    assert response.status_code == 200
    assert response.json()["data"] == []


def test_chat_returns_clear_error_without_provider(monkeypatch):
    async def unavailable(_request):
        raise provider.ProviderNotConfiguredError

    monkeypatch.setattr("rizqen_ai.main.create_chat_completion", unavailable)
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )
    assert response.status_code == 503
    assert "No model provider is configured" in response.json()["detail"]
