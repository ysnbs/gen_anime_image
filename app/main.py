"""FastAPI app: serve the DCGAN generator as PNG images and a small web UI."""

import io
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import torch
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from src.model import Generator, load_generator

STATIC_DIR = Path(__file__).parent / "static"
MODEL_PATH = os.getenv("MODEL_PATH", "models/generator.pth")
log = logging.getLogger("uvicorn.error")

state = {"G": None, "loaded": False}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if Path(MODEL_PATH).exists():
        state["G"], state["loaded"] = load_generator(MODEL_PATH, device="cpu"), True
    else:
        log.warning("No checkpoint at %s, using an untrained generator", MODEL_PATH)
        state["G"] = Generator(nz=100).eval()
    yield


app = FastAPI(title="Anime Character Studio", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

Seed = Annotated[int, Query(ge=0, le=2**31 - 1)]


def noise(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, state["G"].nz, 1, 1, generator=g)


@torch.no_grad()
def to_png(z: torch.Tensor) -> Response:
    img = state["G"](z)[0]  # (3, 64, 64) in [-1, 1]
    arr = ((img + 1) * 127.5).clamp(0, 255).byte().permute(1, 2, 0).numpy()
    pil = Image.fromarray(arr).resize((256, 256), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": state["loaded"]}


@app.get("/generate")
def generate(seed: Seed):
    return to_png(noise(seed))


@app.get("/mix")
def mix(seed_a: Seed, seed_b: Seed, alpha: Annotated[float, Query(ge=0.0, le=1.0)] = 0.5):
    return to_png((1 - alpha) * noise(seed_a) + alpha * noise(seed_b))
