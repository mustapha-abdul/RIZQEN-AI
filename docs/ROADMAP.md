# RIZQEN AI roadmap

This roadmap is intentionally staged. Each phase should be tested before the next is treated as complete.

## Phase 1 — API foundation (current)
- [x] FastAPI service structure
- [x] OpenAI-compatible chat route
- [x] Configurable model-provider adapter
- [x] Health and model discovery routes
- [x] Automated API contract tests
- [ ] Run CI and verify a deployment
- [ ] Add request authentication and abuse protection before public exposure

## Phase 2 — Product foundation
- User registration, secure password storage and sessions
- PostgreSQL schema and migrations
- Conversation and message persistence
- User data export and deletion controls
- A web chat interface connected to the real API

## Phase 3 — Developer platform
- User-managed API keys (store hashes, show secret only once)
- Usage metering, quotas and rate limits
- API documentation, examples and key revocation
- Billing only after usage and cost controls are reliable

## Phase 4 — Model capability
- Model evaluation suite and transparent model attribution
- Support for self-hosted open-weight models where licences permit
- Nigerian language and context evaluation with consented, properly licensed data
- Fine-tuning experiments with reproducible datasets and benchmarks

## Phase 5 — Independent research
- Build research and ML engineering capacity
- Secure compute funding and lawful, high-quality training data
- Train and evaluate increasingly capable models
- Publish capability claims only when supported by reproducible evaluations

## Non-negotiable principles
- Never fabricate a model response when inference is unavailable.
- Never describe a third-party model as a RIZQEN-trained model.
- Protect user prompts, credentials and personal data.
- Do not expose an unauthenticated, unlimited public inference endpoint.
- Measure quality, latency and cost before scaling.
