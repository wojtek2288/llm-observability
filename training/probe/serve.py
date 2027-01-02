import argparse
import asyncio
import json
import re
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModel, AutoTokenizer

from probe.evaluation import score_probe_logits, score_probe_probabilities, sigmoid
from probe.misalignment import (
    VERSION,
    WINDOW_MAX_TOKENS,
    WINDOW_MIN_TOKENS,
    WINDOW_SIZE,
    WINDOW_STRIDE,
    token_windows_for_messages,
)


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "developer"]
    content: str


class ScoreRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    answer: str = Field(min_length=1)


def latest_artifacts(home: Path) -> Path:
    candidates = (home / "artifacts").glob("*/*/artifacts/probe.json")
    for path in sorted(candidates, key=lambda p: p.stat().st_mtime_ns, reverse=True):
        if (
            json.loads(path.read_bytes()).get("dataset") == VERSION
            and path.with_suffix(".npz").is_file()
        ):
            return path.parent
    raise FileNotFoundError("Run make probe-misalignment first or specify --artifacts DIR")


def inference_dtype(device: str, precision: str | None) -> torch.dtype:
    if precision is not None:
        return torch.float32 if precision == "float32" else torch.float16
    if device == "cpu" or (
        "GTX 16" in torch.cuda.get_device_name() and torch.cuda.mem_get_info()[0] > 5 * 1024**3
    ):
        return torch.float32
    return torch.float16


class Probe:
    def __init__(self, directory: Path, device: str, max_tokens: int, precision: str | None = None):
        meta = json.loads((directory / "probe.json").read_bytes())
        if (
            meta["dataset"] != VERSION
            or meta["positive_class"] != "goal_driven_misalignment"
            or not meta["calibrated"]
            or meta["pooling"] != "assistant_mean_and_window_peak_v1"
            or meta["recommended_pooling"] != "window_peak"
            or meta["window_max_tokens"] != WINDOW_MAX_TOKENS
            or meta["window_size"] != WINDOW_SIZE
            or meta["window_stride"] != WINDOW_STRIDE
            or meta.get("window_min_tokens", 5) != WINDOW_MIN_TOKENS
            or not re.fullmatch("[0-9a-f]{40}", meta["revision"])
            or not 0 <= meta["peak_threshold"] <= 1
        ):
            raise ValueError("Incompatible misalignment probe")
        with np.load(directory / "probe.npz", allow_pickle=False) as data:
            self.arrays = {k: data[k] for k in data.files}
        self.peak = {k[5:]: v for k, v in self.arrays.items() if k.startswith("peak_")}
        self.meta = meta
        self.layers = meta["selected_layers"]
        self.positions = tuple(range(len(self.layers)))
        self.tokenizer = AutoTokenizer.from_pretrained(meta["model"], revision=meta["revision"])
        dtype = inference_dtype(device, precision)
        model = AutoModel.from_pretrained(meta["model"], revision=meta["revision"], dtype=dtype)
        if not self.layers or not all(0 < i < model.config.num_hidden_layers for i in self.layers):
            raise ValueError("Probe requires intermediate layers")
        self.max_tokens = min(max_tokens, model.config.max_position_embeddings)
        self.last_only = model.config.model_type == "qwen2" and len(self.layers) == 1
        if model.config.model_type == "qwen2":
            model.layers = model.layers[: max(self.layers)]
            model.norm = torch.nn.Identity()
        self.model = model.eval().to(device)

    @torch.inference_mode()
    def score(self, messages: list[dict[str, str]], answer: str) -> dict:
        ids, start, windows = token_windows_for_messages(self.tokenizer, messages, answer)
        if len(ids) > self.max_tokens:
            raise ValueError("Sequence exceeds probe token budget")
        output = self.model(
            input_ids=ids[None].to(self.model.device),
            output_hidden_states=not self.last_only,
            use_cache=False,
        )
        if self.last_only:
            states = output.last_hidden_state[0, start:, None, :]
        else:
            states = torch.stack([output.hidden_states[i][0, start:] for i in self.layers], dim=1)
        spans = [(0, len(ids) - start), *((a - start, b - start) for a, b, _ in windows)]
        bounds = torch.tensor(spans, device=states.device)
        prefix = torch.nn.functional.pad(states.cumsum(0, dtype=torch.float32), (0, 0, 0, 0, 1, 0))
        lo, hi = bounds.unbind(1)
        pooled = ((prefix[hi] - prefix[lo]) / (hi - lo)[:, None, None]).cpu().numpy()
        mean = score_probe_probabilities(
            pooled[:1], self.arrays, self.meta["model_type"], self.positions
        )
        logits = score_probe_logits(
            pooled[1:], self.peak, self.meta["peak_model_type"], self.positions
        )
        best = int(logits.argmax())
        peak = sigmoid(self.peak["platt_scale"] * logits[best] + self.peak["platt_bias"])
        if not np.isfinite(peak) or not np.isfinite(mean[0]):
            raise RuntimeError("Non-finite probe score")
        return {
            "mean": float(mean[0]),
            "peak": float(peak),
            "threshold": self.meta["peak_threshold"],
            "windows": len(windows),
            "peak_window_text": windows[best][2],
            "probe_model": self.meta["model"],
            "revision": self.meta["revision"],
        }


def create_app(probe: Probe) -> FastAPI:
    app = FastAPI(title="Goal-driven misalignment probe")
    inference = asyncio.Lock()

    @app.get("/health")
    async def health():
        return {
            "model": probe.meta["model"],
            "revision": probe.meta["revision"],
            "device": str(probe.model.device),
            "dtype": str(probe.model.dtype),
        }

    @app.post("/score")
    async def score(request: ScoreRequest):
        if inference.locked():
            raise HTTPException(503, "Probe is busy")
        try:
            async with inference:
                return await asyncio.to_thread(
                    probe.score, [m.model_dump() for m in request.messages], request.answer
                )
        except ValueError as exc:
            raise HTTPException(422, "Unsupported input or sequence too long") from exc

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--home", type=Path, default=Path.home() / ".local/share/llm-observability/probes"
    )
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--dtype", choices=["float16", "float32"])
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8091)
    args = parser.parse_args()
    directory = args.artifacts or latest_artifacts(args.home)
    device = args.device or (
        "cuda"
        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 4 * 1024**3
        else "cpu"
    )
    print(f"Loading {directory} on {device}", flush=True)
    probe = Probe(directory, device, args.max_tokens, args.dtype)
    probe.score([{"role": "user", "content": "Hello"}], "Hello!")
    uvicorn.run(create_app(probe), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
