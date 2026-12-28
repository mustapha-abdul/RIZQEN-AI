from fastapi.testclient import TestClient

from rizqen_ai.main import app
from rizqen_ai import provider


client = TestClient(app)


def test_root_identifies_service():
    response = client.get("/")
    assert response.status_code == 200
    assert "RIZQEN AI" in response.text
    assert "chatForm" in response.text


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



def test_experimental_model_reports_unconfigured(monkeypatch):
    monkeypatch.delenv("RIZQEN_CHECKPOINT", raising=False)
    monkeypatch.setenv("RIZQEN_NUMPY_CHECKPOINT", "/tmp/rizqen-test-checkpoint-does-not-exist.npz")
    response = client.get("/experimental/model")
    assert response.status_code == 200
    assert response.json()["available"] is False
    assert response.json()["stage"] == "experimental"


def test_experimental_generate_requires_checkpoint(monkeypatch):
    monkeypatch.delenv("RIZQEN_CHECKPOINT", raising=False)
    monkeypatch.setenv("RIZQEN_NUMPY_CHECKPOINT", "/tmp/rizqen-test-checkpoint-does-not-exist.npz")
    response = client.post(
        "/experimental/generate",
        json={"prompt": "Hello RIZQEN"},
    )
    assert response.status_code == 503
    assert "RIZQEN_CHECKPOINT" in response.json()["detail"]


def test_experimental_generate_validates_limits():
    response = client.post(
        "/experimental/generate",
        json={"prompt": "Hello", "max_new_tokens": 1000},
    )
    assert response.status_code == 422
