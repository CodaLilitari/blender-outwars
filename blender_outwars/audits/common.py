# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared receipt, schema, and finding-collector utilities for standalone audits."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from ..core.backend import backend_info

AUDIT_SCHEMA = "blender-outwars-audit-v1"
DETAIL_LIMIT = 32


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> tuple[str, int]:
    p = Path(path)
    h = hashlib.sha256()
    size = 0
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def make_receipt(
    label: str,
    *,
    path: str | Path | None = None,
    data: bytes | None = None,
) -> dict[str, Any]:
    """Build a structured SHA-256 receipt for an audit input or output."""
    if data is not None:
        digest = sha256_bytes(data)
        size = len(data)
    elif path is not None:
        digest, size = sha256_file(path)
    else:
        raise ValueError("make_receipt requires either path or data")
    rec: dict[str, Any] = {
        "label": label,
        "sha256": digest,
        "size": size,
    }
    if path is not None:
        rec["path"] = str(Path(path))
    return rec


class FindingCollector:
    """Bounded finding accumulator modelled on Blender-Sith's `auditBudget`."""

    def __init__(self, detail_limit: int = DETAIL_LIMIT) -> None:
        self.detail_limit = detail_limit
        self.issue_counts: dict[str, int] = {}
        self.severity_counts: dict[str, int] = {"error": 0, "warning": 0, "info": 0}
        self.findings: list[dict[str, Any]] = []

    def add(self, code: str, severity: str, message: str, **details: Any) -> None:
        if severity not in self.severity_counts:
            raise ValueError(f"Unknown severity: {severity!r}")
        self.issue_counts[code] = self.issue_counts.get(code, 0) + 1
        self.severity_counts[severity] += 1
        if len(self.findings) < self.detail_limit:
            self.findings.append(
                {
                    "code": code,
                    "severity": severity,
                    "message": message,
                    **details,
                }
            )

    @property
    def total(self) -> int:
        return sum(self.issue_counts.values())

    @property
    def truncated(self) -> bool:
        return self.total > len(self.findings)

    def has_errors(self) -> bool:
        return self.severity_counts["error"] > 0

    def has_warnings(self) -> bool:
        return self.severity_counts["warning"] > 0

    def summary_warnings(self) -> list[str]:
        """Deduplicated human-readable lines for listed findings + overflow totals."""
        lines: list[str] = []
        listed_by_code: dict[str, int] = {}
        for f in self.findings:
            code = f["code"]
            listed_by_code[code] = listed_by_code.get(code, 0) + 1
            lines.append(f"[{f['severity']}] {code}: {f['message']}")
        for code, count in sorted(self.issue_counts.items()):
            omitted = count - listed_by_code.get(code, 0)
            if omitted > 0:
                lines.append(f"[summary] {code}: {omitted} additional finding(s) omitted (total {count})")
        return lines


def runtime_metadata() -> dict[str, Any]:
    return backend_info()
