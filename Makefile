.PHONY: run format lint typecheck test bench check

run:
	uv run llm-observability

format:
	uv run ruff format .

lint:
	uv run ruff check .

typecheck:
	uv run mypy src tests benchmarks

test:
	uv run pytest -v

bench:
	uv run python benchmarks/bench_hotpath.py

check:
	uv run ruff format --check .
	uv run ruff check .
	uv run mypy src tests benchmarks
	uv run pytest -v
	uv run python benchmarks/bench_hotpath.py
