"""Publish complete performance reports as strict JSON."""

import json
import sys
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Any


def is_finite_number(value: Any) -> bool:
    # math.isfinite converts arbitrary precision integers to float and can overflow.
    return (
        type(value) in (int, float)
        and -sys.float_info.max <= value <= sys.float_info.max
    )


def finite_json(report: dict[str, Any]) -> dict[str, Any]:
    """Fail reports that need numeric replacements, preserving intentional nulls."""
    invalid = []

    def normalize(value: Any, path: str) -> Any:
        if type(value) in (int, float) and not is_finite_number(value):
            invalid.append(path)
            return None
        if isinstance(value, dict):
            return {
                key: normalize(item, f"{path}.{key}") for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [
                normalize(item, f"{path}[{index}]") for index, item in enumerate(value)
            ]
        return value

    result = {key: normalize(value, key) for key, value in report.items()}
    if invalid:
        result["ok"] = False
        result["nonfinite_metrics"] = invalid
    return result


def write_result_json(path: Path, report: dict[str, Any]) -> dict[str, Any]:
    """Replace a report only after serialization and a same-directory write succeed.

    Non-finite measurements fail the report and become null.
    Temporary files do not match the CI summary JSON globs.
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
