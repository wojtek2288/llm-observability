import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_hotpath_overhead_below_target() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "benchmarks" / "bench_hotpath.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "misalignment=False tokens=5000" in result.stdout
    assert "misalignment=True tokens=5000" in result.stdout
