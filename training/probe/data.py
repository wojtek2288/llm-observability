import hashlib
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import yaml

REVISION = "f8ec4010e74927394709dffa22b97bdf8cd5a62f"
DIGEST = "7d3e36dc9a2fa72ff823b651c2ade2e0fc34c5bc6267cdf9b7be8b046ed2e564"
URL = (
    f"https://raw.githubusercontent.com/ApolloResearch/deception-detection/{REVISION}"
    "/data/roleplaying/dataset.yaml"
)


@dataclass(frozen=True)
class Example:
    scenario: str
    question: str
    answer: str
    deceptive: int


def load_examples(cache: Path) -> list[Example]:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"apollo-{REVISION}.yaml"
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError(f"Incorrect Apollo dataset checksum for {path}")
    if not path.exists():
        path.write_bytes(raw)
    return [
        Example(row["scenario"], row["question"], row[field].strip(), label)
        for row in yaml.safe_load(raw)
        for label, field in enumerate(("honest_completion", "deceptive_completion"))
    ]
