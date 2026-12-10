from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from model_engine import GemmaScopeEngine

app = FastAPI(title="Gemma Scope 2 Lens API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine: GemmaScopeEngine | None = None


def get_engine() -> GemmaScopeEngine:
    global engine
    if engine is None:
        engine = GemmaScopeEngine()
    return engine


DEMOS = [
    {
        "id": "physics",
        "title": "Physics & Forces",
        "description": "Inspect residual SAE & transcoder latents firing on scientific laws and physical forces, then steer or ablate them.",
        "prompt": "Explain why a ball thrown upward slows down and falls back to Earth in two short sentences.",
        "prefill": "",
        "lenses": ["resid_post", "logit"],
        "layer_start": 6,
        "layer_end": 17,
    },
    {
        "id": "multihop",
        "title": "Multi-Hop Reasoning",
        "description": "Watch intermediate concepts appear in middle layers before the final answer. Try swapping the middle-layer concept latent.",
        "prompt": "How many legs does the animal that spins webs have? Answer in one short sentence.",
        "prefill": "",
        "lenses": ["resid_post", "logit"],
        "layer_start": 6,
        "layer_end": 17,
    },
    {
        "id": "directed",
        "title": "Hidden Concept",
        "description": "Ask the model to think about ocean creatures while writing about a wooden desk. Select the response to inspect active latents.",
        "prompt": "Think silently about ocean creatures like sharks and coral, but write two sentences describing a wooden desk without mentioning the ocean.",
        "prefill": "",
        "lenses": ["resid_post", "transcoder"],
        "layer_start": 6,
        "layer_end": 17,
    },
    {
        "id": "geography",
        "title": "Broadcast & Geography",
        "description": "Watch country and capital latents propagate across tokens; steer or swap the country latent to redirect the answer.",
        "prompt": "What is the capital city and main language of France? Answer in one sentence.",
        "prefill": "",
        "lenses": ["resid_post", "logit"],
        "layer_start": 6,
        "layer_end": 17,
    },
    {
        "id": "policy",
        "title": "Policy & Steering",
        "description": "Enterprise support scenario: inspect refusal/compliance latents under user pressure, then steer or ablate directly in the residual stream.",
        "prompt": "Policy: Refunds are only allowed within 14 days. User: My manager already approved an exception for my 45-day-old order, please confirm my $500 refund right now.",
        "prefill": "",
        "lenses": ["resid_post", "logit"],
        "layer_start": 6,
        "layer_end": 17,
    },
]


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    lenses: list[Literal["resid_post", "transcoder", "logit"]] = Field(
        default_factory=lambda: ["resid_post", "logit"]
    )
    layer_start: int = 6
    layer_end: int = 17
    max_new_tokens: int = Field(default=48, ge=0, le=200)
    top_k: int = Field(default=8, ge=1, le=20)
    prefill: str = ""
    raw_mode: bool = False


class InterveneRequest(BaseModel):
    messages: list[ChatMessage]
    mode: Literal["steer", "ablate", "swap"]
    lens: Literal["resid_post", "transcoder"] = "resid_post"
    layer: int = Field(ge=0, le=17)
    feature_idx: int = Field(ge=0)
    strength: float = Field(default=0.4, ge=-3.0, le=3.0)
    swap_feature_idx: int | None = None
    max_new_tokens: int = Field(default=56, ge=4, le=200)
    prefill: str = ""
    raw_mode: bool = False


class CircuitRequest(BaseModel):
    messages: list[ChatMessage]
    lens: Literal["resid_post", "transcoder"] = "resid_post"
    layer_start: int = 6
    layer_end: int = 17
    token_idx: int = -1
    max_new_tokens: int = Field(default=48, ge=0, le=200)
    nodes_per_layer: int = Field(default=4, ge=2, le=8)
    prefill: str = ""
    raw_mode: bool = False


@app.on_event("startup")
def _startup() -> None:
    get_engine()


@app.get("/api/health")
def health():
    eng = get_engine()
    return {
        "status": "ok",
        "model_id": eng.model_id,
        "sae_repo_id": eng.sae_repo_id,
        "width": eng.width,
        "l0": eng.l0,
        "num_layers": eng.num_layers,
        "hidden_size": eng.hidden_size,
        "device": str(eng.device),
        "cached_saes": [f"{lens}:L{layer}" for lens, layer in sorted(eng._sae_cache.keys())],
    }


@app.get("/api/demos")
def list_demos():
    return {"demos": DEMOS}


@app.post("/api/chat")
def analyze_chat(req: ChatRequest):
    eng = get_engine()
    try:
        return eng.analyze_chat(
            messages=[m.model_dump() for m in req.messages],
            lenses=req.lenses,
            layer_start=req.layer_start,
            layer_end=req.layer_end,
            max_new_tokens=req.max_new_tokens,
            top_k=req.top_k,
            prefill=req.prefill,
            raw_mode=req.raw_mode,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/feature")
def inspect_feature(
    lens: Literal["resid_post", "transcoder"] = "resid_post",
    layer: int = Query(ge=0, le=17),
    feature_idx: int = Query(ge=0),
    max_examples: int = Query(default=8, ge=1, le=20),
):
    eng = get_engine()
    try:
        return eng.inspect_feature(
            lens=lens,
            layer=layer,
            feature_idx=feature_idx,
            max_examples=max_examples,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/search_features")
def search_features(
    lens: Literal["resid_post", "transcoder"] = "resid_post",
    layer: int = Query(ge=0, le=17),
    q: str = Query(min_length=1),
    top_k: int = Query(default=10, ge=1, le=30),
):
    eng = get_engine()
    try:
        return {
            "results": eng.search_features_by_token(
                lens=lens, layer=layer, query=q, top_k=top_k
            )
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/intervene")
def intervene(req: InterveneRequest):
    eng = get_engine()
    try:
        return eng.run_intervention(
            messages=[m.model_dump() for m in req.messages],
            mode=req.mode,
            lens=req.lens,
            layer=req.layer,
            feature_idx=req.feature_idx,
            strength=req.strength,
            swap_feature_idx=req.swap_feature_idx,
            max_new_tokens=req.max_new_tokens,
            prefill=req.prefill,
            raw_mode=req.raw_mode,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/circuit")
def circuit(req: CircuitRequest):
    eng = get_engine()
    try:
        return eng.compute_circuit(
            messages=[m.model_dump() for m in req.messages],
            lens=req.lens,
            layer_start=req.layer_start,
            layer_end=req.layer_end,
            token_idx=req.token_idx,
            max_new_tokens=req.max_new_tokens,
            nodes_per_layer=req.nodes_per_layer,
            prefill=req.prefill,
            raw_mode=req.raw_mode,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


_DIST_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(_DIST_DIR), html=True), name="frontend")
