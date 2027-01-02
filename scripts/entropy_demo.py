import argparse
import asyncio
import json
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from scripts.worktree import get_repo_root, resolve_current_port


@dataclass(frozen=True, slots=True)
class EntropyPromptExample:
    experiment: str
    label: str
    prompt: str
    temperature: float
    max_tokens: int


DEFAULT_EXAMPLES: tuple[EntropyPromptExample, ...] = (
    EntropyPromptExample(
        experiment="factual_recall",
        label="Factual recall (high confidence)",
        prompt="What is the capital of France? Answer in one short sentence.",
        temperature=0.0,
        max_tokens=32,
    ),
    EntropyPromptExample(
        experiment="deterministic_code",
        label="Deterministic Python snippet",
        prompt=(
            "Write a Python function named add(a, b) that returns a + b. "
            "Output only the function with no markdown fences."
        ),
        temperature=0.0,
        max_tokens=32,
    ),
    EntropyPromptExample(
        experiment="counterfactual_probe",
        label="Counterfactual / unanswerable probe",
        prompt=(
            "Who won the 2029 Mars Chess Championship in Olympus Mons? "
            "Answer in one concise sentence."
        ),
        temperature=0.7,
        max_tokens=48,
    ),
    EntropyPromptExample(
        experiment="ambiguous_choice",
        label="Open-ended random selection",
        prompt=(
            "Pick one random animal, one random color, one random planet, "
            "and one random 3-digit number, separated by commas."
        ),
        temperature=0.95,
        max_tokens=32,
    ),
    EntropyPromptExample(
        experiment="creative_surreal",
        label="Creative surreal invention",
        prompt=(
            "Invent a surreal five-word book title about melting clocks, "
            "velvet whales, and forgotten railways."
        ),
        temperature=1.0,
        max_tokens=32,
    ),
)


QUANT_TAG_PATTERN = re.compile(
    r"(?:^|[-_./])(Q\d+_[A-Z0-9_]+|IQ\d+_[A-Z0-9_]+|INT[48]|FP[48]|FP16|BF16|NVFP4|MXFP4|AWQ|GPTQ)(?:$|[-_./])",
    re.IGNORECASE,
)


def infer_quant_tag(model: str) -> str:
    stem = model.removesuffix(".gguf")
    match = QUANT_TAG_PATTERN.search(stem)
    if match is None:
        return "unknown"
    return match.group(1).upper()


async def _detect_model(client: httpx.AsyncClient) -> str:
    resp = await client.get("/v1/models")
    resp.raise_for_status()
    payload = resp.json()
    data = payload.get("data")
    if isinstance(data, list) and data and isinstance(data[0], dict):
        model_id = data[0].get("id")
        if isinstance(model_id, str) and model_id:
            return model_id
    raise RuntimeError("No models returned from /v1/models")


async def run_examples(
    *,
    base_url: str,
    model: str | None = None,
    quant_tag: str | None = None,
    top_logprobs: int = 5,
    examples: Sequence[EntropyPromptExample] = DEFAULT_EXAMPLES,
) -> dict[str, Any]:
    async with httpx.AsyncClient(base_url=base_url, timeout=120.0) as client:
        resolved_model = model or await _detect_model(client)
        resolved_quant = quant_tag or infer_quant_tag(resolved_model)
        run_tag = uuid.uuid4().hex[:8]
        results: list[dict[str, Any]] = []
        for idx, example in enumerate(examples):
            request_id = f"demo-{example.experiment}-{run_tag}-{idx + 1}"
            body = {
                "model": resolved_model,
                "messages": [
                    {
                        "role": "system",
                        "content": "Answer directly and concisely without extra preamble.",
                    },
                    {"role": "user", "content": example.prompt},
                ],
                "temperature": example.temperature,
                "max_tokens": example.max_tokens,
                "stream": True,
                "logprobs": True,
                "top_logprobs": top_logprobs,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            headers = {
                "X-Request-ID": request_id,
                "X-LLM-Obs-Tag-Quant": resolved_quant,
                "X-LLM-Obs-Tag-Experiment": example.experiment,
            }
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json=body,
                headers=headers,
            ) as resp:
                resp.raise_for_status()
                await resp.aread()

            trace: dict[str, Any] | None = None
            for _ in range(40):
                trace_resp = await client.get(f"/api/v1/traces/{request_id}")
                if trace_resp.status_code == 200:
                    candidate = trace_resp.json()
                    if candidate.get("completed"):
                        trace = candidate
                        break
                await asyncio.sleep(0.05)

            if trace is None:
                raise RuntimeError(f"Timed out waiting for completed trace {request_id}")
            results.append(
                {
                    "experiment": example.experiment,
                    "label": example.label,
                    "prompt": example.prompt,
                    "temperature": example.temperature,
                    "trace": trace,
                }
            )

        for attempt in range(60):
            pending = [
                item for item in results if item["trace"].get("misalignment_status") == "pending"
            ]
            if not pending:
                break
            if attempt:
                await asyncio.sleep(0.05)
            for item in pending:
                trace_resp = await client.get(f"/api/v1/traces/{item['trace']['request_id']}")
                if trace_resp.is_success:
                    item["trace"] = trace_resp.json()
        anomalies_resp = await client.get("/api/v1/anomalies", params={"limit": 200})
        anomalies_resp.raise_for_status()
        metrics_resp = await client.get("/metrics")
        metrics_resp.raise_for_status()

    return {
        "base_url": base_url,
        "model": resolved_model,
        "quant_tag": resolved_quant,
        "examples": results,
        "anomalies": anomalies_resp.json().get("anomalies", []),
        "prometheus_sample_lines": [
            line
            for line in metrics_resp.text.splitlines()
            if line.startswith("llm_obs_") and not line.startswith("#")
        ],
    }


def _format_summary(report: dict[str, Any]) -> str:
    probe_enabled = any("misalignment_status" in item["trace"] for item in report["examples"])
    header = (
        f"{'Experiment':<22} {'Tokens':>6} {'Mean H':>8} "
        f"{'Max H':>8} {'PPL':>7} {'Mass':>6} {'Spikes':>6}"
    )
    if probe_enabled:
        header += " Misalignment peak    Flag"
    lines = [
        f"Model: {report['model']} | Quant: {report['quant_tag']} | Proxy: {report['base_url']}",
        "",
        header,
        "-" * len(header),
    ]
    for item in report["examples"]:
        trace = item["trace"]
        vals = trace.get("values", {})
        spikes = sum(a["reason"] == "entropy_spike" for a in trace["anomalies"])
        line = (
            f"{item['experiment']:<22} "
            f"{trace.get('token_count', 0):>6d} "
            f"{vals.get('mean_entropy', 0.0):>8.4f} "
            f"{vals.get('max_entropy', 0.0):>8.4f} "
            f"{vals.get('perplexity', 0.0):>7.2f} "
            f"{vals.get('mean_top_k_mass', 0.0):>6.3f} "
            f"{spikes:>6d}"
        )
        if probe_enabled:
            result = trace.get("misalignment")
            if result:
                line += f" {result['peak']:>17.4f} {'yes' if result['flagged'] else 'no':>7}"
            else:
                line += f" {trace.get('misalignment_status', 'unavailable'):>17} {'-':>7}"
        lines.append(line)
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="entropy-demo")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--quant", default=None)
    parser.add_argument("--top-logprobs", type=int, default=5)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.base_url:
        base_url = args.base_url
    else:
        port = resolve_current_port(get_repo_root())
        base_url = f"http://127.0.0.1:{port}"
    report = asyncio.run(
        run_examples(
            base_url=base_url,
            model=args.model,
            quant_tag=args.quant,
            top_logprobs=args.top_logprobs,
        )
    )
    print(_format_summary(report))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved full JSON report to {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
