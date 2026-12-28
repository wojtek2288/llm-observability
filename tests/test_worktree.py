import socket
import subprocess
from pathlib import Path

import pytest

from scripts import worktree


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    (repo / ".gitignore").write_text(
        ".env\n.venv/\n.mypy_cache/\n.ruff_cache/\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["git", "add", "README.md", ".gitignore"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)


@pytest.mark.parametrize(
    "branch",
    [
        "feature/quick-worktrees",
        "fix/port-conflict-2",
        "chore/ci",
    ],
)
def test_validate_branch_name_accepts_valid(branch: str) -> None:
    worktree.validate_branch_name(branch)


@pytest.mark.parametrize(
    "branch",
    [
        "main",
        "feat/short-prefix",
        "feature/UpperCase",
        "feature/under_score",
        "fix/",
        "chore/-leading-dash",
    ],
)
def test_validate_branch_name_rejects_invalid(branch: str) -> None:
    with pytest.raises(ValueError, match="Invalid branch name"):
        worktree.validate_branch_name(branch)


def test_allocate_port_is_deterministic_and_avoids_collisions(tmp_path: Path) -> None:
    wt_a = tmp_path / "wt-a"
    wt_a.mkdir()
    first = worktree.allocate_port(wt_a, set(), check_socket=False)
    second = worktree.allocate_port(wt_a, set(), check_socket=False)
    assert first == second
    assert worktree.PORT_RANGE_START <= first < worktree.PORT_RANGE_START + worktree.PORT_RANGE_SIZE

    avoided = worktree.allocate_port(wt_a, {first}, check_socket=False)
    assert avoided != first
    assert avoided == worktree.PORT_RANGE_START + (
        (first - worktree.PORT_RANGE_START + 1) % worktree.PORT_RANGE_SIZE
    )


def test_allocate_port_skips_bound_socket(tmp_path: Path) -> None:
    wt_a = tmp_path / "wt-bound"
    wt_a.mkdir()
    preferred = worktree.allocate_port(wt_a, set(), check_socket=False)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", preferred))
        sock.listen(1)
        assigned = worktree.allocate_port(wt_a, set(), check_socket=True)
    assert assigned != preferred


def test_upsert_env_var_inherits_base_and_updates_in_place(tmp_path: Path) -> None:
    primary_env = tmp_path / "primary.env"
    primary_env.write_text(
        'LLM_OBS_UPSTREAM__BASE_URL="http://127.0.0.1:9090"\nLLM_OBS_SERVER__PORT=8000\n',
        encoding="utf-8",
    )
    linked_env = tmp_path / "linked.env"
    worktree.upsert_env_var(
        linked_env,
        worktree.PORT_ENV_KEY,
        "8421",
        base_env_path=primary_env,
    )
    parsed = worktree.parse_env_file(linked_env)
    assert parsed["LLM_OBS_UPSTREAM__BASE_URL"] == "http://127.0.0.1:9090"
    assert parsed[worktree.PORT_ENV_KEY] == "8421"

    worktree.upsert_env_var(linked_env, worktree.PORT_ENV_KEY, "8422")
    lines = linked_env.read_text(encoding="utf-8").splitlines()
    port_lines = [line for line in lines if line.startswith(f"{worktree.PORT_ENV_KEY}=")]
    assert port_lines == ["LLM_OBS_SERVER__PORT=8422"]


def test_seed_caches_copies_isolated_directories(tmp_path: Path) -> None:
    primary = tmp_path / "primary"
    linked = tmp_path / "linked"
    (primary / ".mypy_cache").mkdir(parents=True)
    (primary / ".mypy_cache" / "cache.db").write_text("v1", encoding="utf-8")
    (primary / ".ruff_cache").mkdir(parents=True)
    (primary / ".ruff_cache" / "tag").write_text("ok", encoding="utf-8")
    linked.mkdir()

    seeded = worktree.seed_caches(linked, primary)
    assert seeded == (".mypy_cache", ".ruff_cache")

    (linked / ".mypy_cache" / "cache.db").write_text("v2", encoding="utf-8")
    assert (primary / ".mypy_cache" / "cache.db").read_text(encoding="utf-8") == "v1"
    assert worktree.seed_caches(linked, primary) == ()
    assert worktree.seed_caches(primary, primary) == ()


def test_worktree_lifecycle_parallel_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    wt_root = tmp_path / "worktrees"
    _init_git_repo(repo)
    (repo / ".env").write_text(
        "LLM_OBS_UPSTREAM__BASE_URL=http://127.0.0.1:8088\n",
        encoding="utf-8",
    )
    (repo / ".mypy_cache").mkdir()
    (repo / ".mypy_cache" / "seed.txt").write_text("warm", encoding="utf-8")
    monkeypatch.setenv(worktree.WORKTREE_DIR_ENV, str(wt_root))

    res_a = worktree.create_worktree(
        "feature/alpha",
        cwd=repo,
        skip_sync=True,
        check_socket=False,
    )
    res_b = worktree.create_worktree(
        "fix/beta",
        cwd=repo,
        skip_sync=True,
        check_socket=False,
    )

    assert res_a.is_linked is True
    assert res_b.is_linked is True
    assert res_a.branch == "feature/alpha"
    assert res_b.branch == "fix/beta"
    assert res_a.port != res_b.port
    assert res_a.port != worktree.DEFAULT_PORT
    assert res_b.port != worktree.DEFAULT_PORT
    assert ".mypy_cache" in res_a.seeded_caches
    assert (res_a.path / ".mypy_cache" / "seed.txt").read_text(encoding="utf-8") == "warm"
    assert worktree.parse_env_file(res_a.path / ".env")["LLM_OBS_UPSTREAM__BASE_URL"] == (
        "http://127.0.0.1:8088"
    )

    res_a_again = worktree.setup_worktree(res_a.path, skip_sync=True, check_socket=False)
    assert res_a_again.port == res_a.port
    assert res_a_again.seeded_caches == ()

    listed = worktree.list_worktrees(repo)
    assert len(listed) == 3
    ports_by_branch = {wt.branch: wt.port for wt in listed}
    assert ports_by_branch["main"] == worktree.DEFAULT_PORT
    assert ports_by_branch["feature/alpha"] == res_a.port
    assert ports_by_branch["fix/beta"] == res_b.port

    with pytest.raises(ValueError, match="primary worktree"):
        worktree.remove_worktree("main", cwd=repo)

    removed_a = worktree.remove_worktree("feature/alpha", cwd=repo, delete_branch=True)
    assert removed_a.path == res_a.path
    assert not res_a.path.exists()

    removed_b = worktree.remove_worktree(str(res_b.path), cwd=repo, delete_branch=True)
    assert removed_b.path == res_b.path
    assert len(worktree.list_worktrees(repo)) == 1


def _git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def test_clean_worktrees_removes_merged_and_gone_while_protecting_active(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    origin = tmp_path / "origin.git"
    subprocess.run(
        ["git", "init", "--bare", "-b", "main", str(origin)],
        check=True,
        capture_output=True,
    )
    repo = tmp_path / "repo"
    wt_root = tmp_path / "worktrees"
    _init_git_repo(repo)
    _git(repo, "remote", "add", "origin", str(origin))
    _git(repo, "push", "-u", "origin", "main")
    monkeypatch.setenv(worktree.WORKTREE_DIR_ENV, str(wt_root))

    fresh = worktree.create_worktree(
        "feature/fresh-parallel",
        cwd=repo,
        skip_sync=True,
        check_socket=False,
    )
    merged_clean = worktree.create_worktree(
        "feature/merged-clean",
        cwd=repo,
        skip_sync=True,
        check_socket=False,
    )
    merged_dirty = worktree.create_worktree(
        "feature/merged-dirty",
        cwd=repo,
        skip_sync=True,
        check_socket=False,
    )
    squash_gone = worktree.create_worktree(
        "feature/squash-gone",
        cwd=repo,
        skip_sync=True,
        check_socket=False,
    )
    wip = worktree.create_worktree(
        "feature/wip",
        cwd=repo,
        skip_sync=True,
        check_socket=False,
    )

    (merged_clean.path / "a.txt").write_text("a\n", encoding="utf-8")
    _git(merged_clean.path, "add", "a.txt")
    _git(merged_clean.path, "commit", "-m", "add a")
    _git(repo, "merge", "--no-ff", "feature/merged-clean", "-m", "merge a")

    (merged_dirty.path / "b.txt").write_text("b\n", encoding="utf-8")
    _git(merged_dirty.path, "add", "b.txt")
    _git(merged_dirty.path, "commit", "-m", "add b")
    _git(repo, "merge", "--no-ff", "feature/merged-dirty", "-m", "merge b")
    (merged_dirty.path / "untracked.txt").write_text("keep\n", encoding="utf-8")

    (squash_gone.path / "c.txt").write_text("c\n", encoding="utf-8")
    _git(squash_gone.path, "add", "c.txt")
    _git(squash_gone.path, "commit", "-m", "add c")
    _git(squash_gone.path, "push", "-u", "origin", "feature/squash-gone")
    _git(repo, "push", "origin", "--delete", "feature/squash-gone")
    _git(repo, "push", "origin", "main")

    (wip.path / "d.txt").write_text("d\n", encoding="utf-8")
    _git(wip.path, "add", "d.txt")
    _git(wip.path, "commit", "-m", "wip d")

    preview = worktree.clean_worktrees(repo, fetch=True, dry_run=True)
    preview_map = {item.branch: item.reason for item in preview}
    assert preview_map == {
        "feature/merged-clean": "merged",
        "feature/squash-gone": "gone",
    }
    assert merged_clean.path.exists()
    assert squash_gone.path.exists()

    cleaned = worktree.clean_worktrees(repo, fetch=False, dry_run=False)
    cleaned_map = {item.branch: item.reason for item in cleaned}
    assert cleaned_map == {
        "feature/merged-clean": "merged",
        "feature/squash-gone": "gone",
    }
    assert not merged_clean.path.exists()
    assert not squash_gone.path.exists()
    assert fresh.path.exists()
    assert merged_dirty.path.exists()
    assert wip.path.exists()


def test_setup_configures_githooks_and_auto_cleans(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    wt_root = tmp_path / "worktrees"
    _init_git_repo(repo)
    (repo / ".githooks").mkdir()
    (repo / ".githooks" / "post-merge").write_text("#!/bin/sh\n", encoding="utf-8")
    _git(repo, "add", ".githooks/post-merge")
    _git(repo, "commit", "-m", "add hook")
    monkeypatch.setenv(worktree.WORKTREE_DIR_ENV, str(wt_root))

    first = worktree.create_worktree(
        "feature/done",
        cwd=repo,
        skip_sync=True,
        check_socket=False,
    )
    assert _git(repo, "config", "--local", "--get", "core.hooksPath") == ".githooks"
    assert _git(repo, "config", "--local", "--get", "fetch.prune") == "true"

    (first.path / "done.txt").write_text("done\n", encoding="utf-8")
    _git(first.path, "add", "done.txt")
    _git(first.path, "commit", "-m", "finish")
    _git(repo, "merge", "--no-ff", "feature/done", "-m", "merge done")

    second = worktree.create_worktree(
        "feature/next",
        cwd=repo,
        skip_sync=True,
        check_socket=False,
    )
    assert [item.branch for item in second.cleaned] == ["feature/done"]
    assert not first.path.exists()
    assert second.path.exists()
