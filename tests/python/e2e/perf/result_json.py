"""Publish complete performance reports as strict JSON."""

import json
import math
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Any


def finite_json(value: Any) -> Any:
    """Use JSON null for non-finite measurements in artifacts and console stats."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    return value


def write_result_json(path: Path, report: dict[str, Any]) -> dict[str, Any]:
    """Replace a report only after serialization and a same-directory write succeed.

    Non-finite measurements become null; validation status remains the caller's
    responsibility. Temporary files do not match the CI summary JSON globs.
    """
    report = finite_json(report)
    contents = json.dumps(report, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    ) as temporary:
        staged = Path(temporary.name)
    try:
        staged.write_text(contents, encoding="utf-8")
        staged.replace(path)
    finally:
        with suppress(OSError):
            staged.unlink(missing_ok=True)
    return report
