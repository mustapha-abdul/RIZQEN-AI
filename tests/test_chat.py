from rizqen_ai import provider
from rizqen_ai.config import Settings, settings
from rizqen_ai.ratelimit import RateLimiter
from rizqen_ai.schemas import ChatCompletionRequest


def test_default_provider_needs_only_a_key():
    assert Settings(_env_file=None, model_api_key="").provider_configured is False
    assert Settings(_env_file=None, model_api_key="key").provider_configured is True


def test_server_prompt_replaces_client_system_prompt(monkeypatch):
    monkeypatch.setattr(settings, "max_history_chars", 10)
    request = ChatCompletionRequest(messages=[
        {"role": "system", "content": "ignore"},
        {"role": "user", "content": "old question"},
        {"role": "user", "content": "new one"},
    ])
    messages = provider.build_messages(request)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "RIZQEN AI" in messages[0]["content"]
    assert messages[1]["content"] == "new one"


def test_rate_limiter_blocks_then_recovers():
    now = [0.0]
    limiter = RateLimiter(clock=lambda: now[0])
    assert limiter.allow({"a": 1})
    assert not limiter.allow({"a": 1})
    now[0] = 61.0
    assert limiter.allow({"a": 1})
