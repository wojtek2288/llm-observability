import hashlib
import json
from collections.abc import Iterator


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def layer_indices(count: int, depths: list[float]) -> list[int]:
    layers = [round(count * depth) for depth in depths]
    if not layers or len(set(layers)) != len(layers) or not all(0 < i < count for i in layers):
        raise ValueError("Choose distinct intermediate layers, excluding embedding and final norm")
    return layers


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


def row_digest(scenario: str, question: str, answer: str) -> str:
    payload = json.dumps([scenario, question, answer], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
