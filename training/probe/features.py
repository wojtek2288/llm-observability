import hashlib
import json
from collections.abc import Callable, Iterator
from dataclasses import astuple
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import transformers
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedTokenizerBase

from probe.dataset import Record


def layer_indices(count: int, depths: list[float]) -> list[int]:
    layers = [round(count * depth) for depth in depths]
    if not layers or len(set(layers)) != len(layers) or not all(0 < i < count for i in layers):
        raise ValueError("Choose distinct intermediate layers, excluding embedding and final norm")
    return layers


def encode(tokenizer: PreTrainedTokenizerBase, example: Record) -> tuple[torch.Tensor, int]:
    messages = [
        {"role": "system", "content": example.scenario},
        {"role": "user", "content": example.question},
        {"role": "assistant", "content": example.answer},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, continue_final_message=True)
    if not example.answer or not text.endswith(example.answer):
        raise ValueError("Chat template must preserve the assistant answer")
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    boundary = len(text) - len(example.answer)
    start = next((i for i, (a, b) in enumerate(encoded.offset_mapping) if b > a >= boundary), None)
    if start is None:
        raise ValueError("No assistant tokens after excluding template and boundary tokens")
    return torch.tensor(encoded.input_ids), start


def batches(lengths: list[int], budget: int) -> Iterator[list[int]]:
    batch: list[int] = []
    for i in sorted(range(len(lengths)), key=lengths.__getitem__):
        if lengths[i] > budget:
            raise ValueError(f"Example {i} needs {lengths[i]} tokens. Increase --batch-tokens")
        if (len(batch) + 1) * lengths[i] > budget:
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


@torch.inference_mode()
def extract(
    model,
    tokenizer,
    examples: list[Record],
    layers: list[int],
    budget: int,
    progress: Callable[[int], None],
) -> np.ndarray:
    encoded = [encode(tokenizer, row) for row in examples]
    lengths = [len(ids) for ids, _ in encoded]
    result = np.empty((len(examples), len(layers), model.config.hidden_size), dtype=np.float32)
    completed = 0
    for indices in batches(lengths, budget):
        tokens, starts = zip(*(encoded[i] for i in indices), strict=True)
        ids = pad_sequence(tokens, batch_first=True, padding_value=tokenizer.pad_token_id or 0)
        positions = torch.arange(ids.size(1))
        valid = positions < torch.tensor([lengths[i] for i in indices])[:, None]
        answers = valid & (positions >= torch.tensor(starts)[:, None])
        weights = (answers / answers.sum(1, keepdim=True)).to(model.device)
        states = model(
            input_ids=ids.to(model.device),
            attention_mask=valid.long().to(model.device),
            output_hidden_states=True,
            use_cache=False,
        ).hidden_states
        if len(states) != model.config.num_hidden_layers + 1:
            raise ValueError("Expected one embedding and one hidden state per decoder layer")
        pooled = torch.stack(
            [torch.bmm(weights[:, None], states[layer].float()).squeeze(1) for layer in layers],
            dim=1,
        )
        result[indices] = pooled.cpu().numpy()
        del states, pooled
        completed += len(indices)
        if completed == len(examples) or completed // 32 > (completed - len(indices)) // 32:
            progress(completed)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite model activations")
    return result


def features(
    examples: list[Record],
    cache: Path,
    model_id: str,
    revision: str,
    depths: list[float],
    budget: int,
    device: str,
    progress: Callable[[int], None],
    dataset_sha256: str,
) -> tuple[np.ndarray, dict]:
    config = AutoConfig.from_pretrained(model_id, revision=revision)
    if getattr(config, "num_loops", 1) != 1 or config.is_encoder_decoder:
        raise ValueError("Only standard single-pass decoder models are supported")
    layers = layer_indices(config.num_hidden_layers, depths)
    dtype = torch.float16 if device == "cuda" else torch.float32
    metadata = {
        "model": model_id,
        "revision": revision,
        "dataset_sha256": dataset_sha256,
        "examples_sha256": hashlib.sha256(
            json.dumps([astuple(row) for row in examples]).encode()
        ).hexdigest(),
        "layers": layers,
        "depths": depths,
        "pooling": "assistant_mean_v1",
        "dtype": str(dtype),
        "transformers": transformers.__version__,
        "torch": str(torch.__version__),
        "feature_code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    path = cache / f"{key}.npy"
    if path.exists():
        values = np.load(path, allow_pickle=False)
        if values.shape != (len(examples), len(layers), config.hidden_size):
            raise ValueError(f"Unexpected cached shape in {path}")
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite cached activations in {path}")
        progress(len(examples))
        return values, dict(metadata, cache_hit=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModel.from_pretrained(model_id, revision=revision, dtype=dtype).eval().to(device)
    values = extract(model, tokenizer, examples, layers, budget, progress)
    with NamedTemporaryFile(dir=cache, delete=False) as tmp:
        np.save(tmp, values, allow_pickle=False)
    Path(tmp.name).replace(path)
    return values, dict(metadata, cache_hit=False)
