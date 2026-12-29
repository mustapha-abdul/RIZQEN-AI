from contextlib import asynccontextmanager
from functools import lru_cache
import os
from time import time
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from rizqen_ai.config import settings
from rizqen_ai.provider import (
    ModelProviderError,
    ProviderNotConfiguredError,
    create_chat_completion,
)
from rizqen_ai.ratelimit import RateLimiter
from rizqen_ai.schemas import ChatCompletionRequest
from rizqen_ai.training.inference import get_checkpoint_status, generate_from_checkpoint
from rizqen_ai.numpy_inference import NumpyRizqenModel, get_numpy_checkpoint_status


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield


app = FastAPI(
    title=settings.app_name,
    description="The first API foundation for the RIZQEN AI platform.",
    version="0.1.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory="static"), name="static")

limiter = RateLimiter()


def enforce_rate_limit(request: Request) -> None:
    # The forwarded address can be spoofed, so the global cap is the backstop.
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    client = forwarded or (request.client.host if request.client else "unknown")
    if not limiter.allow({
        f"client:{client}": settings.rate_limit_per_minute,
        "global": settings.global_rate_limit_per_minute,
    }):
        raise HTTPException(status_code=429, detail="Too many requests. Please wait a minute and try again.")


@lru_cache(maxsize=1)
def load_numpy_model(path: str) -> NumpyRizqenModel:
    return NumpyRizqenModel(path)


@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "rizqen-ai-api",
        "model_provider_configured": settings.provider_configured,
        "local_model_available": get_numpy_checkpoint_status(os.getenv("RIZQEN_NUMPY_CHECKPOINT", "checkpoints/rizqen-foundation.npz"))["available"],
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
async def chat_completions(request: ChatCompletionRequest, http_request: Request):
    if settings.provider_configured:
        enforce_rate_limit(http_request)
    try:
        result = await create_chat_completion(request)
        return JSONResponse(content=result)
    except ProviderNotConfiguredError:
        raise HTTPException(
            status_code=503,
            detail="No model provider is configured. Set MODEL_API_KEY on the server to enable chat.",
        )
    except ModelProviderError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))


class ExperimentalGenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    max_new_tokens: int = Field(default=80, ge=1, le=128)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)


@app.get("/experimental/model")
async def experimental_model_status():
    """Report whether an experimental RIZQEN checkpoint is available."""
    numpy_path = os.getenv("RIZQEN_NUMPY_CHECKPOINT", "checkpoints/rizqen-foundation.npz")
    numpy_status = get_numpy_checkpoint_status(numpy_path)
    if numpy_status["available"]:
        return numpy_status
    return get_checkpoint_status(os.getenv("RIZQEN_CHECKPOINT"))


@app.post("/experimental/generate")
def experimental_generate(request: ExperimentalGenerateRequest, http_request: Request):
    """Sample raw text from the RIZQEN research model; not a production chat API."""
    enforce_rate_limit(http_request)
    numpy_path = os.getenv("RIZQEN_NUMPY_CHECKPOINT", "checkpoints/rizqen-foundation.npz")
    numpy_status = get_numpy_checkpoint_status(numpy_path)
    if numpy_status["available"]:
        try:
            model = load_numpy_model(numpy_path)
            return model.generate(request.prompt, max_new_tokens=request.max_new_tokens, temperature=request.temperature)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc))
    checkpoint_path = os.getenv("RIZQEN_CHECKPOINT")
    status = get_checkpoint_status(checkpoint_path)
    if not status["available"]:
        raise HTTPException(status_code=503, detail=status["message"])
    try:
        return generate_from_checkpoint(
            checkpoint_path,
            request.prompt,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
        )
    except ImportError:
        raise HTTPException(
            status_code=503,
            detail="The training runtime is not installed on this server. Install requirements-training.txt to enable experimental inference.",
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/health/ready")
async def readiness():
    return {
        "status": "ready",
        "model_provider_configured": settings.provider_configured,
        "timestamp": int(time()),
        "request_id": str(uuid4()),
    }
