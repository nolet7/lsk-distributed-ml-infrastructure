"""Inference gateway with OpenAI-compatible and tabular REST endpoints."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from inference_gateway.runtime import (
    generate_llm,
    inflight,
    predict_tabular,
    stream_llm,
    warmup,
)
from lsk_common.auth import Principal, get_principal
from lsk_common.config import get_settings
from lsk_common.db import Deployment, get_engine, session_scope, to_dict
from lsk_common.observability import instrument_request, metrics_response, setup_tracing

app = FastAPI(title="LSK Inference Gateway", version="0.1.0")
setup_tracing(app, "lsk-inference-gateway")


@app.middleware("http")
async def metrics_middleware(request, call_next):  # type: ignore[no-untyped-def]
    return await instrument_request("inference-gateway", request, call_next)


class TabularPredictRequest(BaseModel):
    deployment_id: str
    features: dict[str, float]
    timeout_seconds: float | None = None


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionsRequest(BaseModel):
    model: str = "cpu-mock-llm"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=16, ge=1, le=256)
    temperature: float = 0.0
    stream: bool = False


@app.on_event("startup")
def _startup() -> None:
    get_engine()


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "service": "inference-gateway"}


@app.get("/readyz")
def readyz() -> dict:
    settings = get_settings()
    return {
        "status": "ready",
        "service": "inference-gateway",
        "engine": settings.inference_engine,
        "gpu": False,
        "note": "Local profile uses CPU tabular inference and a labeled CPU mock LLM.",
    }


@app.get("/metrics")
def metrics():
    return metrics_response()


@app.get("/v1/models")
def list_models(principal: Principal = Depends(get_principal)) -> dict:
    _ = principal
    with session_scope() as session:
        deployments = session.query(Deployment).all()
        data = [
            {
                "id": d.name,
                "object": "model",
                "owned_by": d.team,
                "deployment_id": d.id,
                "engine": d.engine,
            }
            for d in deployments
        ]
    data.append(
        {
            "id": "cpu-mock-llm",
            "object": "model",
            "owned_by": "lsk",
            "engine": "cpu-mock-llm",
            "disclaimer": "Deterministic CPU mock; not vLLM.",
        }
    )
    return {"object": "list", "data": data}


@app.post("/v1/predict")
def predict(body: TabularPredictRequest, principal: Principal = Depends(get_principal)) -> dict:
    _ = principal
    settings = get_settings()
    timeout = body.timeout_seconds or settings.inference_timeout_seconds
    try:
        return predict_tabular(body.deployment_id, body.features, timeout)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except RuntimeError as exc:
        code = 429 if "backpressure" in str(exc) else 400
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=422, detail=f"missing feature {exc}") from exc


@app.post("/v1/chat/completions")
async def chat_completions(
    body: ChatCompletionsRequest,
    request: Request,
    principal: Principal = Depends(get_principal),
) -> Any:
    _ = principal
    if body.model not in {"cpu-mock-llm", "lsk-mock"}:
        raise HTTPException(
            status_code=400,
            detail="local profile only serves cpu-mock-llm; GPU vLLM is a production profile",
        )
    prompt = "\n".join(f"{m.role}: {m.content}" for m in body.messages)
    if await request.is_disconnected():
        raise HTTPException(status_code=499, detail="client cancelled")
    if body.stream:
        async def event_stream():
            created = int(time.time())
            for token in stream_llm(prompt, body.max_tokens):
                if await request.is_disconnected():
                    break
                chunk = {
                    "id": "chatcmpl-local",
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": "cpu-mock-llm",
                    "choices": [{"index": 0, "delta": {"content": token + " "}, "finish_reason": None}],
                    "engine": "cpu-mock-llm",
                }
                yield f"data: {json.dumps(chunk)}\n\n"
                await asyncio.sleep(0)
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    result = generate_llm(prompt, body.max_tokens)
    return {
        "id": "chatcmpl-local",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "cpu-mock-llm",
        "engine": "cpu-mock-llm",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result["text"]},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
            "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
        },
        "disclaimer": result["disclaimer"],
    }


@app.post("/internal/warmup/{model_version_id}")
def warmup_model(model_version_id: str) -> dict:
    try:
        warmup(model_version_id)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"readiness failure: {exc}") from exc
    return {"status": "warm", "model_version_id": model_version_id}


@app.get("/internal/deployments/{deployment_id}")
def get_deployment(deployment_id: str) -> dict:
    with session_scope() as session:
        deployment = session.get(Deployment, deployment_id)
        if deployment is None:
            raise HTTPException(status_code=404, detail="deployment not found")
        payload = to_dict(deployment)
        payload["inflight"] = inflight()
        return payload
