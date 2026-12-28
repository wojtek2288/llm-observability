.PHONY: run format lint typecheck test bench check wt-setup wt-new wt-list wt-rm wt-clean wt-prune wt-port

run:
	uv run llm-observability

format:
	uv run ruff format .

lint:
	uv run ruff check .

typecheck:
	uv run mypy src tests benchmarks scripts

test:
	uv run pytest -v

bench:
	uv run python benchmarks/bench_hotpath.py

check:
	uv run ruff format --check .
	uv run ruff check .
	uv run mypy src tests benchmarks scripts
	uv run pytest -v
	uv run python benchmarks/bench_hotpath.py

wt-setup:
	python3 scripts/worktree.py setup

wt-new:
	python3 scripts/worktree.py create $(BRANCH)$(if $(BASE), --base $(BASE),)

wt-list:
	python3 scripts/worktree.py list

wt-rm:
	python3 scripts/worktree.py remove $(TARGET)$(if $(FORCE), --force,)$(if $(DELETE_BRANCH), --delete-branch,)

wt-clean:
	python3 scripts/worktree.py clean$(if $(DRY_RUN), --dry-run,)$(if $(NO_FETCH), --no-fetch,)$(if $(INCLUDE_UNMODIFIED), --include-unmodified,)

wt-prune:
	python3 scripts/worktree.py prune

wt-port:
	python3 scripts/worktree.py port
