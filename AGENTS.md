# Agent Guidelines

## Pull Request Descriptions

Every pull request in this repository MUST contain exactly two top-level sections: `## Description` and `## Validation`.

### `## Description`

- Explain what changed and why in simple, clear words.
- Include short, focused inline code snippets showing the most important parts of the change so a reviewer can understand the design and data flow at a glance without digging through the full diff.
- Keep snippets concise and directly representative of the actual code in the PR.

### `## Validation`

- Explain how you verified that the change works end to end and attach concrete proof.
- End-to-end proof should match the nature of the change — for example:
  - Real API requests and responses with observed timings or latency metrics.
  - Reproducible benchmark output (throughput, p50/p95/p99 latency).
  - Screenshots, plots, or video recordings when UI, dashboards, or visual outputs are involved.
- Summarize all other validation performed, including every test added or updated.
- Describe tests in plain, non-technical words that explain *what user-facing or system behavior each test actually proves*, not just test filenames or internal method names.

## Repository Conventions

- Use `uv` for dependency management and execution (`uv sync`, `uv run ...`).
- Keep code and config files completely free of comments (enforced by CI).
- Run `make check` before opening or updating a PR (`ruff format --check`, `ruff check`, `mypy --strict`, `pytest`, and the hot-path benchmark).
