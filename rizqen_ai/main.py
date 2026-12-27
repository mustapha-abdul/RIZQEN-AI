from contextlib import asynccontextmanager
from time import time
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, FileResponse\nfrom fastapi.staticfiles import StaticFiles

from rizqen_ai.config import settings
from rizqen_ai.provider import (
    ModelProviderError,
    ProviderNotConfiguredError,
    create_chat_completion,
)
from rizqen_ai.schemas import ChatCompletionRequest


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield


app = FastAPI(
    title=settings.app_name,
    description="The first API foundation for the RIZQEN AI platform.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/")
async def root():
    return {
        "name": "RIZQEN AI",
        "service": "API",
        "version": "0.1.0",
        "docs": "/docs",
        "message": "Built in Nigeria. Made for the World.",
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "rizqen-ai-api",
        "model_provider_configured": settings.provider_configured,
    }


@app.get("/v1/models")
async def list_models():
    if not settings.provider_configured:
        return {"object": "list", "data": []}
    return {
        "object": "list",
        "data": [{"id": settings.model_name, "object": "model", "owned_by": "configured-provider"}],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    try:
        result = await create_chat_completion(request)
        # Keep the provider's compatible response structure intact.
        return JSONResponse(content=result)
    except ProviderNotConfiguredError:
        raise HTTPException(
            status_code=503,
            detail="No model provider is configured. Set MODEL_BASE_URL and MODEL_NAME to enable chat.",
        )
    except ModelProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.get("/health/ready")
async def readiness():
    return {
        "status": "ready",
        "model_provider_configured": settings.provider_configured,
        "timestamp": int(time()),
        "request_id": str(uuid4()),
    }
