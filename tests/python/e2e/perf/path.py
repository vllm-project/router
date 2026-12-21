"""Shared artifact roots for performance results and diagnostic run files.

Suites append their own case names, timestamps, and filenames. Keep the
Buildkite artifact globs and dashboard collector in sync when changing roots.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path

_E2E_DIR = Path(__file__).resolve().parents[1]


def get_perf_results_dir(suite: str) -> Path:
    """Result root for every outcome in a performance suite."""
    return _E2E_DIR / "results" / "perf" / suite


def get_perf_run_dir(suite: str) -> Path:
    """Diagnostic run root for a performance suite."""
    return _E2E_DIR / "run" / "perf" / suite


def reserve_timestamped_dir(parent: Path, prefix: str) -> tuple[Path, str]:
    """Exclusively reserve an artifact directory and its sortable UTC timestamp."""
    if not prefix or Path(prefix).name != prefix:
        raise ValueError("artifact prefix must be a single directory name")
    parent.mkdir(parents=True, exist_ok=True)
    instant = datetime.now(timezone.utc)
    while True:
        timestamp = instant.strftime("%Y%m%d_%H%M%S_%f")
        directory = parent / f"{prefix}{timestamp}"
        try:
            directory.mkdir()
        except FileExistsError:
            instant += timedelta(microseconds=1)
        else:
            return directory, timestamp


def retry_result_path(path: Path, retry: int) -> Path:
    """Keep the initial JSON name and append ``-retry-N`` on later attempts."""
    return path.with_stem(f"{path.stem}-retry-{retry}") if retry else path
