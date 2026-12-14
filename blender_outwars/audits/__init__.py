# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone Python + NumPy audit suite and CLI (`blender-outwars-audit`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from .common import AUDIT_SCHEMA, DETAIL_LIMIT, make_receipt, runtime_metadata, sha256_bytes, sha256_file
from .dpc_audit import DPC_AUDIT_TARGETS, audit_dpc, audit_dpc_file
from .motion_audit import DEFAULT_MAX_FRAMES, audit_motion, audit_motion_file
from .tpc_audit import audit_tpc, audit_tpc_file

__all__ = [
    "AUDIT_SCHEMA",
    "DETAIL_LIMIT",
    "DPC_AUDIT_TARGETS",
    "DEFAULT_MAX_FRAMES",
    "audit_dpc",
    "audit_dpc_file",
    "audit_tpc",
    "audit_tpc_file",
    "audit_motion",
    "audit_motion_file",
    "audit_package",
    "make_receipt",
    "sha256_bytes",
    "sha256_file",
    "main",
]


def audit_package(
    dpc_path: str | Path,
    *,
    tpc_path: str | Path | None = None,
    mc_path: str | Path | None = None,
    mc_entry: str | None = None,
    target: str = "retail_env",
) -> dict[str, Any]:
    """Run paired `.DPC` + `.TPC` + optional `.MC` audits into one receipted report."""
    sections: dict[str, Any] = {}
    sections["dpc"] = audit_dpc_file(dpc_path, tpc_path=tpc_path, target=target)
    if tpc_path is not None:
        sections["tpc"] = audit_tpc_file(tpc_path, dpc_path=dpc_path)
    if mc_path is not None:
        sections["motion"] = audit_motion_file(mc_path, dpc_path=dpc_path, entry_name=mc_entry)

    statuses = {k: v["status"] for k, v in sections.items()}
    if any(s in ("over_limits", "incompatible") for s in statuses.values()):
        overall = "over_limits"
    elif any(s == "review" for s in statuses.values()):
        overall = "review"
    else:
        overall = "within_limits"

    return {
        "schema": AUDIT_SCHEMA,
        "kind": "package",
        "status": overall,
        "section_statuses": statuses,
        "runtime": runtime_metadata(),
        "sections": sections,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="blender-outwars-audit",
        description="Standalone Python + NumPy audits for Outwars .DPC, .TPC, and .MC files (no Blender required).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dpc = sub.add_parser("dpc", help="Audit a .DPC model/level (with optional paired .TPC)")
    p_dpc.add_argument("dpc", type=Path)
    p_dpc.add_argument("--tpc", type=Path, default=None)
    p_dpc.add_argument("--target", choices=sorted(DPC_AUDIT_TARGETS), default="retail_env")

    p_tpc = sub.add_parser("tpc", help="Audit a .TPC texture package")
    p_tpc.add_argument("tpc", type=Path)
    p_tpc.add_argument("--dpc", type=Path, default=None)

    p_mc = sub.add_parser("motion", help="Audit a .MC animation (or entry inside motion.ff)")
    p_mc.add_argument("motion", type=Path)
    p_mc.add_argument("--entry", default=None, help="Entry name when auditing motion.ff")
    p_mc.add_argument("--dpc", type=Path, default=None, help="Marine .DPC skeleton for bone-binding check")
    p_mc.add_argument("--loop-seam", action="store_true")

    p_pkg = sub.add_parser("package", help="Audit paired .DPC + .TPC + optional .MC")
    p_pkg.add_argument("dpc", type=Path)
    p_pkg.add_argument("--tpc", type=Path, default=None)
    p_pkg.add_argument("--motion", type=Path, default=None)
    p_pkg.add_argument("--motion-entry", default=None)
    p_pkg.add_argument("--target", choices=sorted(DPC_AUDIT_TARGETS), default="retail_env")

    args = parser.parse_args(argv)
    if args.cmd == "dpc":
        report = audit_dpc_file(args.dpc, tpc_path=args.tpc, target=args.target)
    elif args.cmd == "tpc":
        report = audit_tpc_file(args.tpc, dpc_path=args.dpc)
    elif args.cmd == "motion":
        report = audit_motion_file(
            args.motion, dpc_path=args.dpc, entry_name=args.entry, check_loop_seam=args.loop_seam
        )
    else:
        report = audit_package(
            args.dpc,
            tpc_path=args.tpc,
            mc_path=args.motion,
            mc_entry=args.motion_entry,
            target=args.target,
        )

    print(json.dumps(report, indent=2, sort_keys=False))
    return 0 if report["status"] in ("within_limits", "consistent", "review") else 1


if __name__ == "__main__":
    raise SystemExit(main())
