"""LLM Forge Studio FastAPI backend for status, inference, and exports."""
from __future__ import annotations

import os
from typing import List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

# Keep imports valid both for ``python -m backend.server`` and the documented
# ``python backend/server.py`` command.
try:
    from .exporter import export_model, list_exports
    from .tester import (
        _have_torch,
        batch_inference,
        calculate_metrics,
        generate_response,
        mock_generate,
    )
    from .utils import MODEL_DB, get_gpu_info
except ImportError:
    from exporter import export_model, list_exports
    from tester import (
        _have_torch,
        batch_inference,
        calculate_metrics,
        generate_response,
        mock_generate,
    )
    from utils import MODEL_DB, get_gpu_info

app = FastAPI(
    title="LLM Forge Studio API",
    description="LLM Forge model status, inference, and export API",
    version="1.0.0",
)

_ui_port = os.environ.get("GRADIO_SERVER_PORT", "7860")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        f"http://localhost:{_ui_port}",
        f"http://127.0.0.1:{_ui_port}",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class GenerateRequest(BaseModel):
    prompt: str
    temperature: float = 0.7
    max_tokens: int = 150
    top_p: float = 0.9
    top_k: int = 40
    repetition_penalty: float = 1.1
    model_path: Optional[str] = "./checkpoints"
    local_only: bool = True


class BatchRequest(BaseModel):
    prompts: List[str]
    temperature: float = 0.7
    max_tokens: int = 100
    local_only: bool = True


class ExportRequest(BaseModel):
    formats: List[str] = Field(default_factory=lambda: ["safetensors"])
    push_to_hub: bool = False
    hub_model_id: str = "username/my-model"
    ollama_gguf: str = "model-gguf_q4.gguf"
    local_only: bool = True


@app.get("/")
def root():
    return {
        "name": "LLM Forge Studio API",
        "status": "🚀 Running",
        "version": "1.0.0",
        "endpoints": [
            "/api/generate",
            "/api/batch",
            "/api/status",
            "/api/models",
            "/api/export",
            "/docs",
        ],
    }


@app.get("/api/status")
def get_status():
    return {
        "gpu": get_gpu_info(),
        "exports": list_exports(),
        "checkpoints_exist": os.path.exists("./checkpoints/final_info.json"),
        "server": "FastAPI - LLM Forge",
    }


@app.post("/api/generate")
def api_generate(req: GenerateRequest):
    config = {
        "temperature": req.temperature,
        "max_tokens": req.max_tokens,
        "top_p": req.top_p,
        "top_k": req.top_k,
        "repetition_penalty": req.repetition_penalty,
        "local_only": req.local_only,
    }

    # Generate from a local checkpoint when available. Strict local-only mode
    # reports missing runtimes instead of substituting a placeholder response.
    if _have_torch():
        response_text = "".join(
            generate_response(
                req.prompt,
                config,
                model_path=req.model_path,
                model_type="finetuned",
                base_model_id="Qwen/Qwen2-0.5B-Instruct",
            )
        )
    elif req.local_only:
        response_text = (
            "⚠️ Local-only inference is unavailable because PyTorch and Transformers are not installed. "
            "Install the optional ML runtime to generate responses."
        )
    else:
        response_text = mock_generate(req.prompt, config)

    prompt_tokens = len(req.prompt.split())
    completion_tokens = len(response_text.split())
    return {
        "prompt": req.prompt,
        "response": response_text,
        "config": config,
        "model": req.model_path,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


@app.post("/api/batch")
def api_batch(req: BatchRequest):
    results = batch_inference(
        req.prompts,
        {
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
            "local_only": req.local_only,
        },
    )
    return {"results": results, "count": len(results)}


@app.post("/api/export")
def api_export(req: ExportRequest):
    # Support both Pydantic v1 and v2.
    payload = req.model_dump() if hasattr(req, "model_dump") else req.dict()
    return export_model(payload)


@app.get("/api/models")
def list_models():
    return {"models": MODEL_DB}


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("LLM_FORGE_API_HOST", "127.0.0.1")
    port = int(os.environ.get("LLM_FORGE_API_PORT", "8000"))
    print(f"🚀 Starting LLM Forge FastAPI on {host}:{port}")
    uvicorn.run(app, host=host, port=port)
