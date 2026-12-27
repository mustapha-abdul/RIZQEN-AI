# RIZQEN AI

**Built in Nigeria. Made for the World.**

RIZQEN AI is an independent AI platform project by RIZQEN INTERNATIONAL. The goal is to build useful AI products and developer infrastructure, starting with a reliable API foundation and expanding carefully over time.

> **Honest status:** this repository is the early software foundation. It does not contain a model trained by RIZQEN, and it does not claim to. The first release connects to an explicitly configured OpenAI-compatible model provider. Model ownership and training are longer-term research and engineering goals.

## First milestone

- FastAPI backend with health and model discovery endpoints.
- OpenAI-compatible `POST /v1/chat/completions` endpoint.
- Provider adapter configured through environment variables.
- Clear errors when no model provider is configured; no fabricated AI answers.
- Automated tests for the API contract and missing-provider behavior.
- Docker support for repeatable local development.

## Run locally

Requires Python 3.11+.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn rizqen_ai.main:app --reload
```

Open the interactive API docs at http://127.0.0.1:8000/docs.

To enable actual model responses, set `MODEL_BASE_URL`, `MODEL_API_KEY`, and `MODEL_NAME` in `.env` to credentials and a model endpoint you are authorised to use. Never commit secrets. The backend does not silently choose or impersonate a model.

## API

- `GET /health` — service status and provider configuration status.
- `GET /v1/models` — the configured model, if any.
- `POST /v1/chat/completions` — OpenAI-compatible chat completion request.

Example:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"configured-model","messages":[{"role":"user","content":"Hello"}]}'
```

## Architecture direction

1. **API and inference gateway** — this repository's first milestone.
2. **Accounts and conversation storage** — authentication, saved chats and user controls.
3. **RIZQEN Chat** — accessible web and mobile experiences.
4. **Developer platform** — API keys, usage limits, billing and documentation.
5. **Model development** — evaluation, data governance, fine-tuning and eventually original model research when compute and expertise allow.

The architecture will keep the model provider replaceable. A third-party model used during the early stages must be identified honestly; it is not a RIZQEN-trained model.

## Development

Run tests with:

```bash
pytest
```

See `docs/ROADMAP.md` for staged goals.
