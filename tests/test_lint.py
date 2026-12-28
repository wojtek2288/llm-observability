import subprocess
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _python_files() -> list[Path]:
    files: list[Path] = []
    for directory in ("src", "tests", "benchmarks", "scripts"):
        base = ROOT / directory
        if base.exists():
            files.extend(sorted(base.rglob("*.py")))
    return files


def _config_files() -> list[Path]:
    candidates = [
        ROOT / "pyproject.toml",
        ROOT / ".gitignore",
        ROOT / "Makefile",
        ROOT / "Dockerfile",
    ]
    workflows = ROOT / ".github" / "workflows"
    if workflows.exists():
        candidates.extend(sorted(workflows.glob("*.yml")))
        candidates.extend(sorted(workflows.glob("*.yaml")))
    deploy = ROOT / "deploy"
    if deploy.exists():
        candidates.extend(sorted(deploy.rglob("*.yml")))
        candidates.extend(sorted(deploy.rglob("*.yaml")))
    return [path for path in candidates if path.exists()]


def test_no_comments_in_python_files() -> None:
    violations: list[str] = []
    for path in _python_files():
        with tokenize.open(path) as handle:
            for token in tokenize.generate_tokens(handle.readline):
                if token.type == tokenize.COMMENT:
                    rel = path.relative_to(ROOT)
                    violations.append(f"{rel}:{token.start[0]}: {token.string}")
    assert not violations, "Comments are not allowed:\n" + "\n".join(violations)


def test_no_comments_in_config_files() -> None:
    violations: list[str] = []
    for path in _config_files():
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if line.lstrip().startswith("#"):
                rel = path.relative_to(ROOT)
                violations.append(f"{rel}:{lineno}: {line.strip()}")
    assert not violations, "Comments are not allowed:\n" + "\n".join(violations)


def test_ruff_format() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "ruff", "format", "--check", "."],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_ruff_lint() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "."],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_mypy_strict() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "mypy", "src", "tests", "benchmarks", "scripts"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
