import argparse
import hashlib
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

BRANCH_PATTERN = re.compile(r"^(feature|fix|chore)/[a-z0-9]+(-[a-z0-9]+)*$")
DEFAULT_PORT = 8000
PORT_RANGE_START = 8100
PORT_RANGE_SIZE = 900
PORT_ENV_KEY = "LLM_OBS_SERVER__PORT"
WORKTREE_DIR_ENV = "LLM_OBS_WORKTREE_DIR"
CACHE_DIRS = (".mypy_cache", ".ruff_cache")


@dataclass(frozen=True, slots=True)
class WorktreeInfo:
    path: Path
    head: str
    branch: str | None
    is_primary: bool
    port: int
    has_venv: bool


@dataclass(frozen=True, slots=True)
class CleanedWorktree:
    path: Path
    branch: str
    reason: str


@dataclass(frozen=True, slots=True)
class SetupResult:
    path: Path
    branch: str | None
    port: int
    is_linked: bool
    synced_offline: bool | None
    seeded_caches: tuple[str, ...]
    cleaned: tuple[CleanedWorktree, ...]
    elapsed_seconds: float


def _run_git(
    args: Sequence[str],
    cwd: Path,
    *,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=check,
    )


def get_repo_root(cwd: Path | None = None) -> Path:
    base = cwd or Path.cwd()
    result = _run_git(["rev-parse", "--show-toplevel"], base)
    return Path(result.stdout.strip()).resolve()


def get_primary_root(cwd: Path | None = None) -> Path:
    base = cwd or Path.cwd()
    result = _run_git(["rev-parse", "--path-format=absolute", "--git-common-dir"], base)
    common_dir = Path(result.stdout.strip()).resolve()
    if common_dir.name == ".git":
        return common_dir.parent.resolve()
    return get_repo_root(base)


def get_current_branch(cwd: Path) -> str | None:
    result = _run_git(["symbolic-ref", "--quiet", "--short", "HEAD"], cwd, check=False)
    if result.returncode != 0:
        return None
    branch = result.stdout.strip()
    return branch or None


def validate_branch_name(branch: str) -> None:
    if not BRANCH_PATTERN.match(branch):
        raise ValueError(
            f"Invalid branch name '{branch}'. "
            "Must match feature/<kebab-case>, fix/<kebab-case>, or chore/<kebab-case>."
        )


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        cleaned_key = key.strip()
        cleaned_value = raw_value.strip()
        if (
            len(cleaned_value) >= 2
            and cleaned_value[0] == cleaned_value[-1]
            and cleaned_value[0] in {"'", '"'}
        ):
            cleaned_value = cleaned_value[1:-1]
        if cleaned_key:
            values[cleaned_key] = cleaned_value
    return values


def read_worktree_port(worktree_path: Path, *, default: int = DEFAULT_PORT) -> int:
    env_values = parse_env_file(worktree_path / ".env")
    raw_port = env_values.get(PORT_ENV_KEY)
    if raw_port is None:
        return default
    try:
        port = int(raw_port)
    except ValueError:
        return default
    if 1 <= port <= 65535:
        return port
    return default


def resolve_current_port(cwd: Path | None = None) -> int:
    raw_env_port = os.environ.get(PORT_ENV_KEY)
    if raw_env_port is not None:
        try:
            port = int(raw_env_port)
            if 1 <= port <= 65535:
                return port
        except ValueError:
            pass
    root = get_repo_root(cwd)
    return read_worktree_port(root)


def upsert_env_var(
    env_path: Path,
    key: str,
    value: str,
    *,
    base_env_path: Path | None = None,
) -> None:
    source_path: Path | None = None
    if env_path.is_file():
        source_path = env_path
    elif base_env_path is not None and base_env_path.is_file():
        source_path = base_env_path

    lines: list[str] = (
        source_path.read_text(encoding="utf-8").splitlines() if source_path is not None else []
    )
    updated = False
    new_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            existing_key = stripped.split("=", 1)[0].strip()
            if existing_key == key:
                new_lines.append(f"{key}={value}")
                updated = True
                continue
        new_lines.append(line)
    if not updated:
        new_lines.append(f"{key}={value}")
    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def _is_port_available(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def allocate_port(
    worktree_path: Path,
    used_ports: set[int],
    *,
    check_socket: bool = True,
) -> int:
    digest = hashlib.sha256(str(worktree_path.resolve()).encode("utf-8")).digest()
    offset = int.from_bytes(digest[:4], "big") % PORT_RANGE_SIZE
    for step in range(PORT_RANGE_SIZE):
        candidate = PORT_RANGE_START + ((offset + step) % PORT_RANGE_SIZE)
        if candidate in used_ports:
            continue
        if check_socket and not _is_port_available(candidate):
            continue
        return candidate
    raise RuntimeError("No available port found in worktree port range.")


def list_worktrees(cwd: Path | None = None) -> list[WorktreeInfo]:
    base = cwd or Path.cwd()
    primary = get_primary_root(base)
    result = _run_git(["worktree", "list", "--porcelain"], base)
    worktrees: list[WorktreeInfo] = []
    current_path: Path | None = None
    current_head = ""
    current_branch: str | None = None

    def flush() -> None:
        if current_path is None:
            return
        resolved = current_path.resolve()
        worktrees.append(
            WorktreeInfo(
                path=resolved,
                head=current_head,
                branch=current_branch,
                is_primary=resolved == primary,
                port=read_worktree_port(resolved),
                has_venv=(resolved / ".venv").is_dir(),
            )
        )

    for raw_line in result.stdout.splitlines():
        if not raw_line.strip():
            flush()
            current_path = None
            current_head = ""
            current_branch = None
            continue
        if raw_line.startswith("worktree "):
            current_path = Path(raw_line.removeprefix("worktree ").strip())
        elif raw_line.startswith("HEAD "):
            current_head = raw_line.removeprefix("HEAD ").strip()
        elif raw_line.startswith("branch "):
            ref = raw_line.removeprefix("branch ").strip()
            current_branch = ref.removeprefix("refs/heads/")
    flush()
    return worktrees


def seed_caches(
    worktree_path: Path,
    primary_root: Path,
    cache_dirs: Sequence[str] = CACHE_DIRS,
) -> tuple[str, ...]:
    if worktree_path.resolve() == primary_root.resolve():
        return ()
    seeded: list[str] = []
    for name in cache_dirs:
        src = primary_root / name
        dst = worktree_path / name
        if dst.exists() or not src.is_dir():
            continue
        tmp = worktree_path / f"{name}.seed.{os.getpid()}"
        try:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
            shutil.copytree(src, tmp)
            if not dst.exists():
                os.replace(tmp, dst)
                seeded.append(name)
            else:
                shutil.rmtree(tmp, ignore_errors=True)
        except OSError, shutil.Error:
            shutil.rmtree(tmp, ignore_errors=True)
    return tuple(seeded)


def _uv_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    env.pop("UV_PROJECT_ENVIRONMENT", None)
    return env


def sync_venv(worktree_path: Path) -> bool:
    uv_bin = shutil.which("uv")
    if uv_bin is None:
        raise RuntimeError("uv executable not found on PATH.")
    env = _uv_env()
    has_lock = (worktree_path / "uv.lock").is_file()
    if has_lock:
        offline = subprocess.run(
            [uv_bin, "sync", "--frozen", "--offline"],
            cwd=worktree_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if offline.returncode == 0:
            return True
        online = subprocess.run(
            [uv_bin, "sync", "--frozen"],
            cwd=worktree_path,
            env=env,
            check=False,
        )
        if online.returncode != 0:
            raise RuntimeError("uv sync --frozen failed.")
        return False
    fallback = subprocess.run(
        [uv_bin, "sync"],
        cwd=worktree_path,
        env=env,
        check=False,
    )
    if fallback.returncode != 0:
        raise RuntimeError("uv sync failed.")
    return False


def ensure_worktree_env(
    worktree_path: Path,
    primary_root: Path,
    *,
    check_socket: bool = True,
) -> int:
    resolved = worktree_path.resolve()
    primary = primary_root.resolve()
    if resolved == primary:
        return read_worktree_port(resolved)

    env_path = resolved / ".env"
    existing_values = parse_env_file(env_path)
    if PORT_ENV_KEY in existing_values:
        return read_worktree_port(resolved)

    used_ports = {wt.port for wt in list_worktrees(resolved) if wt.path.resolve() != resolved}
    port = allocate_port(resolved, used_ports, check_socket=check_socket)
    upsert_env_var(
        env_path,
        PORT_ENV_KEY,
        str(port),
        base_env_path=primary / ".env",
    )
    return port


def ensure_git_config(primary_root: Path) -> None:
    hooks_dir = primary_root / ".githooks"
    if hooks_dir.is_dir():
        existing_hooks = _run_git(
            ["config", "--local", "--get", "core.hooksPath"],
            primary_root,
            check=False,
        )
        if existing_hooks.returncode != 0 or not existing_hooks.stdout.strip():
            _run_git(["config", "--local", "core.hooksPath", ".githooks"], primary_root)
    existing_prune = _run_git(
        ["config", "--local", "--get", "fetch.prune"],
        primary_root,
        check=False,
    )
    if existing_prune.returncode != 0 or not existing_prune.stdout.strip():
        _run_git(["config", "--local", "fetch.prune", "true"], primary_root)


def _has_remote(primary_root: Path, remote: str = "origin") -> bool:
    result = _run_git(["remote", "get-url", remote], primary_root, check=False)
    return result.returncode == 0


def _is_worktree_clean(worktree_path: Path) -> bool:
    result = _run_git(["status", "--porcelain"], worktree_path, check=False)
    return result.returncode == 0 and not result.stdout.strip()


def _upstream_track(primary_root: Path, branch: str) -> str:
    result = _run_git(
        ["for-each-ref", "--format=%(upstream:track)", f"refs/heads/{branch}"],
        primary_root,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def _resolve_clean_base_ref(primary_root: Path, base: str | None) -> str:
    if base:
        return base
    if _ref_exists("refs/remotes/origin/main", primary_root):
        return "origin/main"
    if _ref_exists("refs/heads/main", primary_root):
        return "main"
    return "HEAD"


def _first_parent_commits(primary_root: Path, base_ref: str) -> set[str]:
    result = _run_git(["rev-list", "--first-parent", base_ref], primary_root, check=False)
    if result.returncode != 0:
        return set()
    return {line.strip() for line in result.stdout.splitlines() if line.strip()}


def _is_ancestor(primary_root: Path, ancestor: str, descendant: str) -> bool:
    result = _run_git(
        ["merge-base", "--is-ancestor", ancestor, descendant], primary_root, check=False
    )
    return result.returncode == 0


def clean_worktrees(
    cwd: Path | None = None,
    *,
    base: str | None = None,
    fetch: bool = True,
    dry_run: bool = False,
    include_unmodified: bool = False,
) -> list[CleanedWorktree]:
    current = get_repo_root(cwd)
    primary = get_primary_root(current)
    if fetch and _has_remote(primary):
        _run_git(["fetch", "--prune", "origin"], primary, check=False)

    candidates = [
        wt
        for wt in list_worktrees(primary)
        if not wt.is_primary and wt.path != current and wt.branch is not None
    ]
    if not candidates:
        if not dry_run:
            _run_git(["worktree", "prune"], primary, check=False)
        return []

    base_ref = _resolve_clean_base_ref(primary, base)
    first_parents: set[str] | None = None
    cleaned: list[CleanedWorktree] = []

    for wt in candidates:
        if wt.branch is None or not wt.path.exists() or not _is_worktree_clean(wt.path):
            continue

        reason: str | None = None
        if _upstream_track(primary, wt.branch) == "[gone]":
            reason = "gone"
        elif _is_ancestor(primary, f"refs/heads/{wt.branch}", base_ref):
            if first_parents is None:
                first_parents = _first_parent_commits(primary, base_ref)
            head_sha = _run_git(["rev-parse", f"refs/heads/{wt.branch}"], primary).stdout.strip()
            if head_sha not in first_parents:
                reason = "merged"
            elif include_unmodified:
                reason = "unmodified"

        if reason is None:
            continue

        if not dry_run:
            _run_git(["worktree", "remove", str(wt.path)], primary)
            branch_flag = "-D" if reason == "gone" else "-d"
            _run_git(["branch", branch_flag, wt.branch], primary, check=False)
        cleaned.append(CleanedWorktree(path=wt.path, branch=wt.branch, reason=reason))

    if not dry_run:
        _run_git(["worktree", "prune"], primary, check=False)
    return cleaned


def setup_worktree(
    worktree_path: Path | None = None,
    *,
    skip_sync: bool = False,
    check_socket: bool = True,
    auto_clean: bool = True,
) -> SetupResult:
    started = time.perf_counter()
    target = get_repo_root(worktree_path)
    primary = get_primary_root(target)
    is_linked = target != primary
    ensure_git_config(primary)
    port = ensure_worktree_env(target, primary, check_socket=check_socket)
    seeded = seed_caches(target, primary) if is_linked else ()
    synced_offline: bool | None = None
    if not skip_sync:
        synced_offline = sync_venv(target)
    cleaned: tuple[CleanedWorktree, ...] = ()
    if auto_clean:
        try:
            cleaned = tuple(clean_worktrees(target, fetch=False, dry_run=False))
        except OSError, subprocess.CalledProcessError:
            cleaned = ()
    elapsed = time.perf_counter() - started
    return SetupResult(
        path=target,
        branch=get_current_branch(target),
        port=port,
        is_linked=is_linked,
        synced_offline=synced_offline,
        seeded_caches=seeded,
        cleaned=cleaned,
        elapsed_seconds=elapsed,
    )


def default_worktree_path(primary_root: Path, branch: str) -> Path:
    custom_dir = os.environ.get(WORKTREE_DIR_ENV)
    base_dir = (
        Path(custom_dir).expanduser().resolve()
        if custom_dir
        else primary_root.parent / ".worktrees" / primary_root.name
    )
    slug = branch.replace("/", "-")
    return base_dir / slug


def _ref_exists(ref: str, cwd: Path) -> bool:
    result = _run_git(["show-ref", "--verify", "--quiet", ref], cwd, check=False)
    return result.returncode == 0


def _resolve_base_ref(primary_root: Path, base: str | None) -> str:
    if base:
        return base
    if _ref_exists("refs/remotes/origin/main", primary_root):
        return "origin/main"
    return "HEAD"


def create_worktree(
    branch: str,
    *,
    cwd: Path | None = None,
    base: str | None = None,
    path: Path | None = None,
    fetch: bool = False,
    allow_any_branch: bool = False,
    skip_sync: bool = False,
    check_socket: bool = True,
) -> SetupResult:
    primary = get_primary_root(cwd)
    branch_exists = _ref_exists(f"refs/heads/{branch}", primary)
    if not branch_exists and not allow_any_branch:
        validate_branch_name(branch)
    if fetch:
        _run_git(["fetch", "origin"], primary)

    target_path = (
        path.expanduser().resolve() if path is not None else default_worktree_path(primary, branch)
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if branch_exists:
        _run_git(["worktree", "add", str(target_path), branch], primary)
    else:
        base_ref = _resolve_base_ref(primary, base)
        _run_git(["worktree", "add", "-b", branch, str(target_path), base_ref], primary)

    return setup_worktree(target_path, skip_sync=skip_sync, check_socket=check_socket)


def remove_worktree(
    target: str,
    *,
    cwd: Path | None = None,
    force: bool = False,
    delete_branch: bool = False,
) -> WorktreeInfo:
    primary = get_primary_root(cwd)
    worktrees = list_worktrees(primary)
    target_path = Path(target).expanduser()
    resolved_target = target_path.resolve() if target_path.exists() else None

    matched: WorktreeInfo | None = None
    for wt in worktrees:
        if wt.branch == target or wt.path.name == target:
            matched = wt
            break
        if resolved_target is not None and wt.path == resolved_target:
            matched = wt
            break
    if matched is None:
        raise ValueError(f"Worktree not found for '{target}'.")
    if matched.is_primary:
        raise ValueError("Refusing to remove the primary worktree.")

    args = ["worktree", "remove"]
    if force:
        args.append("--force")
    args.append(str(matched.path))
    _run_git(args, primary)
    _run_git(["worktree", "prune"], primary)
    if delete_branch and matched.branch is not None:
        flag = "-D" if force else "-d"
        _run_git(["branch", flag, matched.branch], primary)
    return matched


def prune_worktrees(cwd: Path | None = None) -> str:
    primary = get_primary_root(cwd)
    result = _run_git(["worktree", "prune", "-v"], primary)
    return result.stdout.strip()


def _format_worktrees(worktrees: Sequence[WorktreeInfo]) -> str:
    lines: list[str] = []
    for wt in worktrees:
        role = "primary" if wt.is_primary else "linked"
        branch_label = wt.branch or f"detached:{wt.head[:8]}"
        venv_label = "venv:ok" if wt.has_venv else "venv:missing"
        lines.append(
            f"{role:7} port={wt.port} {venv_label:12} branch={branch_label} path={wt.path}"
        )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="worktree")
    sub = parser.add_subparsers(dest="command", required=True)

    setup_parser = sub.add_parser("setup")
    setup_parser.add_argument("--path", type=Path, default=None)
    setup_parser.add_argument("--skip-sync", action="store_true")
    setup_parser.add_argument("--no-clean", action="store_true")

    create_parser = sub.add_parser("create")
    create_parser.add_argument("branch")
    create_parser.add_argument("--base", default=None)
    create_parser.add_argument("--path", type=Path, default=None)
    create_parser.add_argument("--fetch", action="store_true")
    create_parser.add_argument("--allow-any-branch", action="store_true")
    create_parser.add_argument("--skip-sync", action="store_true")

    sub.add_parser("list")

    remove_parser = sub.add_parser("remove")
    remove_parser.add_argument("target")
    remove_parser.add_argument("--force", action="store_true")
    remove_parser.add_argument("--delete-branch", action="store_true")

    clean_parser = sub.add_parser("clean")
    clean_parser.add_argument("--base", default=None)
    clean_parser.add_argument("--no-fetch", action="store_true")
    clean_parser.add_argument("--dry-run", action="store_true")
    clean_parser.add_argument("--include-unmodified", action="store_true")
    clean_parser.add_argument("--auto", action="store_true")
    clean_parser.add_argument("--quiet", action="store_true")

    sub.add_parser("prune")
    sub.add_parser("port")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "setup":
            result = setup_worktree(
                args.path,
                skip_sync=args.skip_sync,
                auto_clean=not args.no_clean,
            )
            sync_mode = (
                "skipped"
                if result.synced_offline is None
                else ("offline" if result.synced_offline else "online")
            )
            caches = ",".join(result.seeded_caches) if result.seeded_caches else "none"
            print(
                f"worktree ready: path={result.path} branch={result.branch or 'detached'} "
                f"port={result.port} sync={sync_mode} caches={caches} "
                f"cleaned={len(result.cleaned)} elapsed={result.elapsed_seconds:.2f}s"
            )
            return 0
        if args.command == "create":
            result = create_worktree(
                args.branch,
                base=args.base,
                path=args.path,
                fetch=args.fetch,
                allow_any_branch=args.allow_any_branch,
                skip_sync=args.skip_sync,
            )
            print(
                f"created worktree: path={result.path} branch={result.branch or 'detached'} "
                f"port={result.port} cleaned={len(result.cleaned)} "
                f"elapsed={result.elapsed_seconds:.2f}s"
            )
            return 0
        if args.command == "list":
            print(_format_worktrees(list_worktrees()))
            return 0
        if args.command == "remove":
            removed = remove_worktree(
                args.target,
                force=args.force,
                delete_branch=args.delete_branch,
            )
            print(f"removed worktree: path={removed.path} branch={removed.branch or 'detached'}")
            return 0
        if args.command == "clean":
            cleaned = clean_worktrees(
                base=args.base,
                fetch=not (args.no_fetch or args.auto),
                dry_run=args.dry_run,
                include_unmodified=args.include_unmodified and not args.auto,
            )
            if not cleaned:
                if not args.quiet:
                    print("no worktrees to clean")
                return 0
            prefix = "would clean" if args.dry_run else "cleaned"
            for item in cleaned:
                print(f"{prefix}: branch={item.branch} reason={item.reason} path={item.path}")
            return 0
        if args.command == "prune":
            output = prune_worktrees()
            print(output or "nothing to prune")
            return 0
        if args.command == "port":
            print(resolve_current_port())
            return 0
    except (ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        detail = exc.stderr.strip() if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        print(f"error: {detail}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
