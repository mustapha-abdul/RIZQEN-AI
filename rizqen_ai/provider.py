import httpx

from rizqen_ai.config import settings
from rizqen_ai.schemas import ChatCompletionRequest


class ProviderNotConfiguredError(Exception):
    pass


class ModelProviderError(Exception):
    pass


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

    try:
        async with httpx.AsyncClient(timeout=settings.model_timeout_seconds) as client:
            response = await client.post(endpoint, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise ModelProviderError("The configured model provider could not complete the request.") from exc

    if not isinstance(data, dict) or not isinstance(data.get("choices"), list):
        raise ModelProviderError("The configured model provider returned an invalid response.")
    return data
