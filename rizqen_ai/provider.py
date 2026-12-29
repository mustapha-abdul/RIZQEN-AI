import logging

import httpx

from rizqen_ai.config import settings
from rizqen_ai.schemas import ChatCompletionRequest


logger = logging.getLogger(__name__)


class ProviderNotConfiguredError(Exception):
    pass


class ModelProviderError(Exception):
    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


def build_messages(request: ChatCompletionRequest) -> list[dict]:
    """Add the server's identity prompt and keep only the most recent history."""
    kept: list[dict] = []
    used = 0
    for message in reversed(request.messages):
        if message.role == "system":
            continue
        used += len(message.content)
        if kept and used > settings.max_history_chars:
            break
        kept.append(message.model_dump())
    system = settings.system_prompt.replace("{model}", settings.model_name)
    return [{"role": "system", "content": system}, *reversed(kept)]


async def create_chat_completion(request: ChatCompletionRequest) -> dict:
    """Forward a chat request to the explicitly configured OpenAI-compatible provider."""
    if not settings.provider_configured:
        raise ProviderNotConfiguredError

    endpoint = settings.model_base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if settings.model_api_key:
        headers["Authorization"] = f"Bearer {settings.model_api_key}"

    payload = request.model_dump(exclude_none=True)
    payload["model"] = settings.model_name
    payload["messages"] = build_messages(request)
    payload["max_tokens"] = min(request.max_tokens or settings.max_output_tokens, settings.max_output_tokens)
    if "gpt-oss" in settings.model_name:
        payload["reasoning_effort"] = "low"

    try:
        async with httpx.AsyncClient(timeout=settings.model_timeout_seconds) as client:
            response = await client.post(endpoint, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        logger.warning("Model provider returned HTTP %s: %s", status, exc.response.text[:300])
        if status == 429:
            raise ModelProviderError("RIZQEN has reached its usage limit. Please try again later.", 429) from exc
        if status in (401, 403):
            raise ModelProviderError("The model provider rejected the server's API key.") from exc
        raise ModelProviderError("The configured model provider could not complete the request.") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise ModelProviderError("The configured model provider could not complete the request.") from exc

    if not isinstance(data, dict) or not isinstance(data.get("choices"), list):
        raise ModelProviderError("The configured model provider returned an invalid response.")
    choices = data["choices"]
    message = choices[0].get("message") if choices and isinstance(choices[0], dict) else None
    if not isinstance(message, dict) or not message.get("content"):
        raise ModelProviderError("The model returned an empty response. Try a shorter question.")
    return data
