# AGENTS.md

## Repo Rules

- Use `uv` and run `make check` before pushing.
- Do not add comments to code or config files.
- Branch names must follow `feature/<kebab-case>`, `fix/<kebab-case>`, or `chore/<kebab-case>`.
- Always work in a dedicated git worktree instead of editing directly in `main` (`make wt-new BRANCH=<type>/<kebab-case>`, or `make wt-setup` in an existing worktree).
- Use `make wt-port` instead of assuming port `8000` when running or querying the proxy in a worktree.

## Pull Request Descriptions

Every PR description must contain exactly two sections:

- `## Description`: Explain the change in simple words and include concise inline code snippets of the most important changes.
- `## Validation`: Include concrete proof of end-to-end validation (real API requests/responses with timings, performance metrics, images, or video) and describe in simple, non-technical words what each added or updated test actually verifies.
