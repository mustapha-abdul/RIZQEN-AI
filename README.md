# RIZQEN AI

**Built in Nigeria. Made for the World.**

RIZQEN AI is an independent AI platform project by RIZQEN INTERNATIONAL. The goal is to build useful AI products and developer infrastructure, starting with a reliable API foundation and expanding carefully over time.

> **Honest status:** RIZQEN has completed a tiny from-scratch CPU training experiment using its own byte-level Transformer and a small original smoke corpus. This proves the training pipeline works; it does **not** create a useful general-purpose assistant. The web chat still requires an explicitly configured OpenAI-compatible provider. The experimental checkpoint runtime is separate and must be explicitly supplied to the server.

## Turn chat on

1. Create a free API key at https://console.groq.com/keys.
2. In the Render dashboard, open the service, then Environment, and add `MODEL_API_KEY` with that key.
3. Save and deploy.

The default model is `openai/gpt-oss-20b` hosted by Groq. It is a third-party model, not one RIZQEN trained. To use another OpenAI-compatible provider, set `MODEL_BASE_URL` and `MODEL_NAME` too. Request limits are set by `RATE_LIMIT_PER_MINUTE` and `GLOBAL_RATE_LIMIT_PER_MINUTE`.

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

To enable model responses locally, set `MODEL_API_KEY` in `.env`. Never commit secrets. The backend does not silently choose or impersonate a model.

## API

- `GET /health` — service status and provider configuration status.
- `GET /v1/models` — the configured model, if any.
- `POST /v1/chat/completions` — OpenAI-compatible chat completion request (requires a configured provider).
- `GET /experimental/model` — reports whether a local RIZQEN research checkpoint is available.\n- `POST /experimental/generate` — generates raw next-byte samples from that checkpoint; not an assistant/chat endpoint.

Example:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"configured-model","messages":[{"role":"user","content":"Hello"}]}'
```

### Experimental checkpoint inference

Install the training dependency as well as the API dependencies:

```bash
pip install -r requirements.txt -r requirements-training.txt
```

Set `RIZQEN_CHECKPOINT` to the path of a checkpoint created by the RIZQEN training script, then start the API. For example:

```bash
RIZQEN_CHECKPOINT=checkpoints/rizqen-0.1.pt uvicorn rizqen_ai.main:app --reload
```

Check `GET /experimental/model`, then send `POST /experimental/generate` with JSON such as `{"prompt":"RIZQEN","max_new_tokens":40,"temperature":0.8}`. The generated text is an unaligned research sample and may be incoherent. The hosted Render service does not have a checkpoint configured by default.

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
