.PHONY: run format lint typecheck test bench check wt-setup wt-new wt-list wt-rm wt-clean wt-prune wt-port obs-up obs-down obs-status obs-demo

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

obs-up:
	uv run python -m scripts.observability up$(if $(FULL), --full,)$(if $(LANGFUSE_ONLY), --langfuse-only,)

obs-down:
	uv run python -m scripts.observability down$(if $(VOLUMES), --volumes,)$(if $(FULL), --full,)

obs-status:
	uv run python -m scripts.observability status

obs-demo:
	uv run python -m scripts.entropy_demo$(if $(OUTPUT), --output-json $(OUTPUT),)

.PHONY: probe-mlflow probe-train probe-test probe-dataset probe-rationalization

PROBE_HOME ?= $(HOME)/.local/share/llm-observability/probes
PROBE_ENV = MLFLOW_DISABLE_TELEMETRY=1 MLFLOW_DISABLE_AGENT_HINT=1

probe-mlflow:
	mkdir -p "$(PROBE_HOME)"
	$(PROBE_ENV) uv run --directory training --locked mlflow server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri "sqlite:///$(PROBE_HOME)/mlflow.db" --artifacts-destination "$(PROBE_HOME)/artifacts"

probe-dataset:
	uv run --directory training --locked python -m probe.dataset

probe-train: probe-dataset
	$(PROBE_ENV) OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 uv run --directory training --locked python -u -m probe.train $(ARGS)

probe-rationalization:
	$(PROBE_ENV) OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 uv run --directory training --locked python -u -m probe.rationalization train $(ARGS)

probe-test:
	$(PROBE_ENV) uv run --directory training --locked pytest -q
