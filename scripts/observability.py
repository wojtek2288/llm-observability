import argparse
import json
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

from scripts.worktree import get_repo_root, resolve_current_port

DEFAULT_PROMETHEUS_PORT = 9090
DEFAULT_GRAFANA_PORT = 3001
DEFAULT_LANGFUSE_PORT = 3002
DEFAULT_LANGFUSE_ADMIN_EMAIL = "admin@llm-observability.local"
DEFAULT_LANGFUSE_PUBLIC_KEY = "pk-lf-llm-observability"
COMPOSE_RELATIVE_PATH = Path("deploy") / "observability" / "docker-compose.yml"
RUNTIME_TARGETS_DIR_NAME = ".obs-runtime"


def write_scrape_targets(
    repo_root: Path,
    *,
    proxy_host: str = "host.docker.internal",
    proxy_port: int,
    env_label: str = "local",
) -> Path:
    targets_dir = repo_root / RUNTIME_TARGETS_DIR_NAME
    targets_dir.mkdir(parents=True, exist_ok=True)
    target_file = targets_dir / "proxy.json"
    payload = [
        {
            "targets": [f"{proxy_host}:{proxy_port}"],
            "labels": {
                "env": env_label,
                "component": "proxy",
            },
        }
    ]
    target_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return targets_dir


def _compose_env(repo_root: Path, targets_dir: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    if targets_dir is not None:
        env["OBS_TARGETS_DIR"] = str(targets_dir.resolve())
    env.setdefault("PROMETHEUS_PORT", str(DEFAULT_PROMETHEUS_PORT))
    env.setdefault("GRAFANA_PORT", str(DEFAULT_GRAFANA_PORT))
    env.setdefault("LANGFUSE_PORT", str(DEFAULT_LANGFUSE_PORT))
    return env


def _run_compose(
    repo_root: Path,
    args: Sequence[str],
    *,
    targets_dir: Path | None = None,
    profile_full: bool = False,
) -> int:
    compose_file = repo_root / COMPOSE_RELATIVE_PATH
    cmd = ["docker", "compose", "-f", str(compose_file)]
    if profile_full:
        cmd.extend(["--profile", "full"])
    cmd.extend(args)
    result = subprocess.run(
        cmd,
        cwd=repo_root,
        env=_compose_env(repo_root, targets_dir=targets_dir),
        check=False,
    )
    return result.returncode


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="observability")
    sub = parser.add_subparsers(dest="command", required=True)

    up_parser = sub.add_parser("up")
    up_parser.add_argument("--proxy-host", default="host.docker.internal")
    up_parser.add_argument("--proxy-port", type=int, default=None)
    up_parser.add_argument("--full", action="store_true")
    up_parser.add_argument("--langfuse-only", action="store_true")

    down_parser = sub.add_parser("down")
    down_parser.add_argument("--volumes", action="store_true")
    down_parser.add_argument("--full", action="store_true")

    sub.add_parser("status")

    targets_parser = sub.add_parser("write-targets")
    targets_parser.add_argument("--proxy-host", default="host.docker.internal")
    targets_parser.add_argument("--proxy-port", type=int, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    repo_root = get_repo_root()
    prom_port = int(os.environ.get("PROMETHEUS_PORT", DEFAULT_PROMETHEUS_PORT))
    grafana_port = int(os.environ.get("GRAFANA_PORT", DEFAULT_GRAFANA_PORT))
    langfuse_port = int(os.environ.get("LANGFUSE_PORT", DEFAULT_LANGFUSE_PORT))
    langfuse_email = os.environ.get("LANGFUSE_ADMIN_EMAIL", DEFAULT_LANGFUSE_ADMIN_EMAIL)
    langfuse_pk = os.environ.get("LANGFUSE_PUBLIC_KEY", DEFAULT_LANGFUSE_PUBLIC_KEY)

    if args.command == "write-targets":
        port = args.proxy_port if args.proxy_port is not None else resolve_current_port(repo_root)
        targets_dir = write_scrape_targets(
            repo_root,
            proxy_host=args.proxy_host,
            proxy_port=port,
        )
        print(f"wrote scrape target {args.proxy_host}:{port} -> {targets_dir / 'proxy.json'}")
        return 0

    if args.command == "up":
        port = (
            args.proxy_port
            if args.proxy_port is not None
            else (8000 if args.full else resolve_current_port(repo_root))
        )
        host = "proxy" if args.full else args.proxy_host
        targets_dir = write_scrape_targets(repo_root, proxy_host=host, proxy_port=port)
        compose_args = ["up", "-d", "--wait"]
        if args.full:
            compose_args.append("--build")
        if args.langfuse_only:
            compose_args.extend(["langfuse-web", "langfuse-worker"])
            if args.full:
                compose_args.append("proxy")
        code = _run_compose(
            repo_root, compose_args, targets_dir=targets_dir, profile_full=args.full
        )
        if code == 0:
            if not args.langfuse_only:
                print(f"Prometheus: http://127.0.0.1:{prom_port}")
                print(f"Grafana:    http://127.0.0.1:{grafana_port}")
                print(f"Scrape:     {host}:{port}/metrics")
            print(f"Langfuse:   http://127.0.0.1:{langfuse_port} (login: {langfuse_email})")
            print(f"LangfusePK: {langfuse_pk}")
        return code

    if args.command == "down":
        compose_args = ["down"]
        if args.volumes:
            compose_args.append("-v")
        return _run_compose(repo_root, compose_args, profile_full=args.full)

    if args.command == "status":
        port = resolve_current_port(repo_root)
        code = _run_compose(repo_root, ["ps"])
        print(f"Proxy:      http://127.0.0.1:{port}/metrics")
        print(f"Traces:     http://127.0.0.1:{port}/api/v1/traces")
        print(f"Prometheus: http://127.0.0.1:{prom_port}")
        print(f"Grafana:    http://127.0.0.1:{grafana_port}")
        print(f"Langfuse:   http://127.0.0.1:{langfuse_port} (login: {langfuse_email})")
        return code

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
