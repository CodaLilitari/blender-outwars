#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Companion local stdio MCP server (`blender-outwars-mcp`) for Outwars models & animations.

Modelled on Blender-Sith's companion MCP server:
- Strictly scopes all file reads to configured `allowed_roots` (rejects relative
  paths, `..`, symlinks/junctions, oversized files, and out-of-root paths).
- Runs bounded inspect, audit, export (OBJ, glTF 2.0, BVH), and package-validation
  jobs without requiring Blender, writing outputs strictly inside unique job folders
  under `job_root` and never modifying input files.
- Emits structured JSON results with SHA-256 receipts for all inputs and outputs,
  plus full JSON Schema (Draft 2020-12) definitions for every tool.
- Implements JSON-RPC 2.0 / MCP stdio directly on Python stdlib (zero extra SDK
  install required).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import time
from typing import Any
import uuid

from . import __version__
from .audits import (
    AUDIT_SCHEMA,
    DPC_AUDIT_TARGETS,
    audit_dpc,
    audit_motion,
    audit_tpc,
    make_receipt,
    sha256_bytes,
    sha256_file,
)
from .core import (
    FfArchive,
    OPCODE_NAMES,
    OP_MESH,
    OP_SWITCH,
    OP_VOLUME,
    backend_info,
    export_bvh,
    export_gltf,
    export_obj,
    extract_skeleton,
    parse_dpc,
    parse_mc,
    parse_tpc,
    validate_extension_zip,
)

MCP_PROTOCOL_VERSION = "2024-11-05"
MAX_INPUT_BYTES = 64 * 1024 * 1024


class PathSandboxError(ValueError):
    """Raised when a path violates allowed_roots, symlink, or file-type rules."""


def _is_link(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def _check_safe_path(value: Any, *, directory: bool = False, exists: bool = True) -> Path:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise PathSandboxError("Expected a non-empty absolute path")
    supplied = Path(value)
    if not supplied.is_absolute() or ".." in supplied.parts:
        raise PathSandboxError(f"Path must be absolute with no '..' components: {value!r}")
    lexical = Path(os.path.abspath(supplied))
    for part in (lexical, *lexical.parents):
        if os.path.lexists(part) and _is_link(part):
            raise PathSandboxError(f"Symlink/junction route is forbidden: {part}")
    if exists:
        if directory and not lexical.is_dir():
            raise PathSandboxError(f"Expected existing directory: {value!r}")
        if not directory and not lexical.is_file():
            raise PathSandboxError(f"Expected existing regular file: {value!r}")
    return lexical.resolve()


def _safe_stem(name: str, fallback: str = "export") -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in name).strip("_")
    return cleaned[:64] or fallback


class OutwarsMcpService:
    """Bounded, path-sandboxed MCP service for Outwars models, textures, and motions."""

    def __init__(
        self,
        allowed_roots: list[str | Path],
        job_root: str | Path,
        *,
        max_input_bytes: int = MAX_INPUT_BYTES,
    ) -> None:
        if not allowed_roots:
            raise ValueError("At least one allowed_root directory must be configured")
        self.allowed_roots: list[Path] = [
            _check_safe_path(str(r), directory=True, exists=True) for r in allowed_roots
        ]
        self.job_root: Path = _check_safe_path(str(job_root), directory=True, exists=False)
        self.job_root.mkdir(parents=True, exist_ok=True)
        self.max_input_bytes = int(max_input_bytes)

    def resolve_input(self, raw_path: Any, *, allowed_suffixes: tuple[str, ...] | None = None) -> Path:
        p = _check_safe_path(raw_path, directory=False, exists=True)
        if not any(p == root or root in p.parents for root in self.allowed_roots):
            raise PathSandboxError(f"Path is outside configured allowed_roots: {p}")
        if allowed_suffixes and p.suffix.lower() not in allowed_suffixes:
            raise PathSandboxError(
                f"File extension {p.suffix!r} not allowed (expected {', '.join(allowed_suffixes)})"
            )
        size = p.stat().st_size
        if size > self.max_input_bytes:
            raise PathSandboxError(
                f"Input file {p.name} is {size} bytes (exceeds limit {self.max_input_bytes})"
            )
        return p

    def _new_job_dir(self, tool_name: str) -> tuple[str, Path]:
        job_id = f"{tool_name}-{uuid.uuid4().hex[:12]}"
        jdir = self.job_root / job_id
        jdir.mkdir(parents=True, exist_ok=False)
        return job_id, jdir

    def _read_dpc_source(
        self, dpc_path: Any, entry_name: str | None = None
    ) -> tuple[Any, dict[str, Any], str]:
        p = self.resolve_input(dpc_path, allowed_suffixes=(".dpc", ".ff"))
        raw = p.read_bytes()
        if p.suffix.lower() == ".ff":
            if not entry_name:
                raise ValueError("entry_name is required when reading a .dpc from a .ff archive")
            arc = FfArchive.from_bytes(raw, source_name=p.name)
            payload = arc.read_entry(entry_name)
            dpc = parse_dpc(payload)
            receipts = {
                "dpc_archive": make_receipt("dpc_archive", path=p, data=raw),
                "dpc": make_receipt(entry_name, data=payload),
            }
            return dpc, receipts, entry_name
        dpc = parse_dpc(raw)
        return dpc, {"dpc": make_receipt("dpc", path=p, data=raw)}, p.name

    def _read_tpc_source(
        self, tpc_path: Any, entry_name: str | None = None
    ) -> tuple[Any, dict[str, Any], str]:
        p = self.resolve_input(tpc_path, allowed_suffixes=(".tpc", ".ff"))
        raw = p.read_bytes()
        if p.suffix.lower() == ".ff":
            if not entry_name:
                raise ValueError("tpc_entry is required when reading a .tpc from a .ff archive")
            arc = FfArchive.from_bytes(raw, source_name=p.name)
            payload = arc.read_entry(entry_name)
            tpc = parse_tpc(payload)
            receipts = {
                "tpc_archive": make_receipt("tpc_archive", path=p, data=raw),
                "tpc": make_receipt(entry_name, data=payload),
            }
            return tpc, receipts, entry_name
        tpc = parse_tpc(raw)
        return tpc, {"tpc": make_receipt("tpc", path=p, data=raw)}, p.name

    def _read_motion_source(
        self, motion_path: Any, entry_name: str | None = None
    ) -> tuple[Any, dict[str, Any], str]:
        p = self.resolve_input(motion_path, allowed_suffixes=(".mc", ".ff"))
        raw = p.read_bytes()
        if p.suffix.lower() == ".ff":
            if not entry_name:
                raise ValueError("entry_name is required when reading a .mc from a .ff archive")
            arc = FfArchive.from_bytes(raw, source_name=p.name)
            payload = arc.read_entry(entry_name)
            motion = parse_mc(payload, source_name=entry_name)
            receipts = {
                "motion_archive": make_receipt("motion_archive", path=p, data=raw),
                "motion": make_receipt(entry_name, data=payload),
            }
            return motion, receipts, entry_name
        motion = parse_mc(raw, source_name=p.name)
        return motion, {"motion": make_receipt("motion", path=p, data=raw)}, p.name

    def _write_job_receipt(self, job_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
        rec_path = job_dir / "receipt.json"
        text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
        rec_path.write_text(text, encoding="utf-8")
        digest, size = sha256_file(rec_path)
        return {"path": str(rec_path), "sha256": digest, "size": size}

    # --- Tool Schemas (JSON Schema Draft 2020-12) ---

    def tool_definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "server_info",
                "description": "Return configured allowed_roots, job_root, resource limits, backend status, and supported tools.",
                "inputSchema": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
            {
                "name": "inspect_dpc",
                "description": "Inspect an allowlisted Outwars .DPC model/level (or .dpc entry inside a .FF archive) and return structural counts + SHA-256 receipt.",
                "inputSchema": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "object",
                    "required": ["dpc_path"],
                    "properties": {
                        "dpc_path": {"type": "string", "description": "Absolute path to a .dpc or .ff archive beneath allowed_roots"},
                        "entry_name": {"type": "string", "description": "Entry name when dpc_path is a .ff archive (e.g. scout_ma.dpc)"},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "audit_dpc",
                "description": "Run standalone Python/NumPy retail budget, geometry, bounding-sphere, UV, and texture audits on a .DPC (+ optional .TPC) with SHA-256 receipts.",
                "inputSchema": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "object",
                    "required": ["dpc_path"],
                    "properties": {
                        "dpc_path": {"type": "string"},
                        "entry_name": {"type": "string"},
                        "tpc_path": {"type": "string"},
                        "tpc_entry": {"type": "string"},
                        "target": {"type": "string", "enum": sorted(DPC_AUDIT_TARGETS), "default": "retail_env"},
                        "check_geometry": {"type": "boolean", "default": True},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "audit_tpc",
                "description": "Audit an allowlisted .TPC texture package (512-slot table, dimensions, 256-colour palettes, 0x10 see-through keys) with SHA-256 receipts.",
                "inputSchema": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "object",
                    "required": ["tpc_path"],
                    "properties": {
                        "tpc_path": {"type": "string"},
                        "tpc_entry": {"type": "string"},
                        "dpc_path": {"type": "string"},
                        "dpc_entry": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "inspect_motion",
                "description": "Inspect a .MC animation file or list/inspect clips inside an allowlisted motion.ff archive with SHA-256 receipt.",
                "inputSchema": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "object",
                    "required": ["motion_path"],
                    "properties": {
                        "motion_path": {"type": "string"},
                        "entry_name": {"type": "string", "description": "Optional .mc entry inside motion.ff (omit to list all entries)"},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "audit_motion",
                "description": "Audit a .MC animation (or motion.ff entry) for frame limits, angle pops, root jumps, and optional .DPC marine skeleton binding.",
                "inputSchema": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "object",
                    "required": ["motion_path"],
                    "properties": {
                        "motion_path": {"type": "string"},
                        "entry_name": {"type": "string"},
                        "dpc_path": {"type": "string"},
                        "dpc_entry": {"type": "string"},
                        "max_frames": {"type": "integer", "minimum": 1, "maximum": 100000, "default": 1024},
                        "pop_angle_deg": {"type": "number", "minimum": 1.0, "maximum": 180.0, "default": 90.0},
                        "pop_root_dist": {"type": "number", "minimum": 1.0, "maximum": 100000.0, "default": 250.0},
                        "check_loop_seam": {"type": "boolean", "default": False},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "export_obj",
                "description": "Export an allowlisted .DPC (+ optional .TPC and .MC pose) into a unique job folder as Wavefront OBJ/MTL/PNG with SHA-256 receipts.",
                "inputSchema": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "object",
                    "required": ["dpc_path"],
                    "properties": {
                        "dpc_path": {"type": "string"},
                        "entry_name": {"type": "string"},
                        "tpc_path": {"type": "string"},
                        "tpc_entry": {"type": "string"},
                        "motion_path": {"type": "string"},
                        "motion_entry": {"type": "string"},
                        "frame": {"type": "integer", "minimum": 0, "default": 0},
                        "inside_zones": {"type": "boolean", "default": True},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "export_gltf",
                "description": "Export an allowlisted .DPC (+ optional .TPC and .MC animation) into a unique job folder as glTF 2.0 (.glb or .gltf) for OpenOutwars Enhanced Renderer.",
                "inputSchema": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "object",
                    "required": ["dpc_path"],
                    "properties": {
                        "dpc_path": {"type": "string"},
                        "entry_name": {"type": "string"},
                        "tpc_path": {"type": "string"},
                        "tpc_entry": {"type": "string"},
                        "motion_path": {"type": "string"},
                        "motion_entry": {"type": "string"},
                        "format": {"type": "string", "enum": ["glb", "gltf"], "default": "glb"},
                        "unit_scale": {"type": "number", "minimum": 0.0001, "maximum": 100.0, "default": 0.03125},
                        "inside_zones": {"type": "boolean", "default": True},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "export_bvh",
                "description": "Export an allowlisted .MC (or motion.ff entry) bound to a marine .DPC skeleton into a unique job folder as BioVision .BVH with SHA-256 receipts.",
                "inputSchema": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "object",
                    "required": ["motion_path", "dpc_path"],
                    "properties": {
                        "motion_path": {"type": "string"},
                        "entry_name": {"type": "string"},
                        "dpc_path": {"type": "string"},
                        "dpc_entry": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "validate_package",
                "description": "Validate a built Blender 4.2+ extension .zip OR a paired Outwars .DPC/.TPC/.MC asset package with SHA-256 receipts.",
                "inputSchema": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "object",
                    "properties": {
                        "extension_zip": {"type": "string", "description": "Path to a built blender-outwars .zip beneath allowed_roots"},
                        "dpc_path": {"type": "string"},
                        "dpc_entry": {"type": "string"},
                        "tpc_path": {"type": "string"},
                        "tpc_entry": {"type": "string"},
                        "motion_path": {"type": "string"},
                        "motion_entry": {"type": "string"},
                        "target": {"type": "string", "enum": sorted(DPC_AUDIT_TARGETS), "default": "retail_env"},
                    },
                    "additionalProperties": False,
                },
            },
        ]

    # --- Tool Dispatch ---

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments or {}
        if not isinstance(args, dict):
            raise ValueError("Tool arguments must be a JSON object")

        handlers = {
            "server_info": self._tool_server_info,
            "inspect_dpc": self._tool_inspect_dpc,
            "audit_dpc": self._tool_audit_dpc,
            "audit_tpc": self._tool_audit_tpc,
            "inspect_motion": self._tool_inspect_motion,
            "audit_motion": self._tool_audit_motion,
            "export_obj": self._tool_export_obj,
            "export_gltf": self._tool_export_gltf,
            "export_bvh": self._tool_export_bvh,
            "validate_package": self._tool_validate_package,
        }
        if name not in handlers:
            raise KeyError(f"Unknown tool: {name!r}")
        t0 = time.monotonic()
        result = handlers[name](args)
        result["elapsed_seconds"] = round(time.monotonic() - t0, 4)
        return result

    def _tool_server_info(self, _args: dict[str, Any]) -> dict[str, Any]:
        return {
            "status": "passed",
            "server": "blender-outwars-mcp",
            "version": __version__,
            "protocol_version": MCP_PROTOCOL_VERSION,
            "audit_schema": AUDIT_SCHEMA,
            "allowed_roots": [str(r) for r in self.allowed_roots],
            "job_root": str(self.job_root),
            "max_input_bytes": self.max_input_bytes,
            "runtime": backend_info(),
            "tools": [t["name"] for t in self.tool_definitions()],
        }

    def _tool_inspect_dpc(self, args: dict[str, Any]) -> dict[str, Any]:
        dpc, receipts, label = self._read_dpc_source(args["dpc_path"], args.get("entry_name"))
        ops = collections.Counter(OPCODE_NAMES.get(n.opcode, f"op_{n.opcode}") for n in dpc.nodes.values())
        meshes = dpc.meshes()
        total_polys = sum(len(n.mesh.polygons) for n in meshes if n.mesh is not None)
        total_uniq_verts = sum(len(n.mesh.used_vertex_indices()) for n in meshes if n.mesh is not None)
        skel = extract_skeleton(dpc)
        return {
            "status": "passed",
            "source": label,
            "inputs": receipts,
            "dpc": {
                "version": dpc.version,
                "timestamp": dpc.timestamp,
                "base": hex(dpc.base),
                "special_id": dpc.special_id,
                "root_shift": dpc.root_shift,
                "root_count": len(dpc.roots),
                "node_count": len(dpc.nodes),
                "nodes_by_opcode": dict(sorted(ops.items())),
                "mesh_count": len(meshes),
                "polygon_count": total_polys,
                "total_unique_mesh_vertices": total_uniq_verts,
                "switch_ids": sorted(dpc.ids_by_opcode(OP_SWITCH).keys()),
                "volume_ids": sorted(dpc.ids_by_opcode(OP_VOLUME).keys()),
                "heightfield_count": len(dpc.heightfields()),
                "skeleton_bones": [sb.bone for sb in skel],
            },
        }

    def _tool_audit_dpc(self, args: dict[str, Any]) -> dict[str, Any]:
        dpc, receipts, label = self._read_dpc_source(args["dpc_path"], args.get("entry_name"))
        tpc = None
        if args.get("tpc_path"):
            tpc, t_rec, _ = self._read_tpc_source(args["tpc_path"], args.get("tpc_entry"))
            receipts.update(t_rec)

        report = audit_dpc(
            dpc,
            tpc=tpc,
            target=args.get("target", "retail_env"),
            receipts=receipts,
            check_geometry=bool(args.get("check_geometry", True)),
        )
        job_id, job_dir = self._new_job_dir("audit_dpc")
        report_path = job_dir / "report.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        r_sha, r_size = sha256_file(report_path)
        result = {
            "status": "passed",
            "job_id": job_id,
            "job_directory": str(job_dir),
            "source": label,
            "inputs": receipts,
            "audit": report,
            "report": {"path": str(report_path), "sha256": r_sha, "size": r_size},
        }
        result["receipt"] = self._write_job_receipt(job_dir, result)
        return result

    def _tool_audit_tpc(self, args: dict[str, Any]) -> dict[str, Any]:
        tpc, receipts, label = self._read_tpc_source(args["tpc_path"], args.get("tpc_entry"))
        dpc = None
        if args.get("dpc_path"):
            dpc, d_rec, _ = self._read_dpc_source(args["dpc_path"], args.get("dpc_entry"))
            receipts.update(d_rec)
        report = audit_tpc(tpc, dpc=dpc, receipts=receipts)
        job_id, job_dir = self._new_job_dir("audit_tpc")
        report_path = job_dir / "report.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        r_sha, r_size = sha256_file(report_path)
        result = {
            "status": "passed",
            "job_id": job_id,
            "job_directory": str(job_dir),
            "source": label,
            "inputs": receipts,
            "audit": report,
            "report": {"path": str(report_path), "sha256": r_sha, "size": r_size},
        }
        result["receipt"] = self._write_job_receipt(job_dir, result)
        return result

    def _tool_inspect_motion(self, args: dict[str, Any]) -> dict[str, Any]:
        p = self.resolve_input(args["motion_path"], allowed_suffixes=(".mc", ".ff"))
        entry = args.get("entry_name")
        if p.suffix.lower() == ".ff" and not entry:
            raw = p.read_bytes()
            arc = FfArchive.from_bytes(raw, source_name=p.name)
            return {
                "status": "passed",
                "source": p.name,
                "inputs": {"archive": make_receipt("motion_archive", path=p, data=raw)},
                "archive_entries": [
                    {"name": e.name, "offset": e.offset, "size": e.size}
                    for e in arc.entries
                ],
                "entry_count": len(arc.entries),
            }
        motion, receipts, label = self._read_motion_source(str(p), entry)
        ys = [motion.root_position(f)[1] for f in range(motion.frame_count)] if motion.frame_count else [0]
        active = [
            c
            for c in range(1, 19)
            if motion.frame_count > 0 and bool((motion.frames[:, c, :] != 0).any())
        ]
        return {
            "status": "passed",
            "source": label,
            "inputs": receipts,
            "motion": {
                "frame_count": motion.frame_count,
                "extra_bytes": len(motion.extra_bytes),
                "root_height_min": min(ys),
                "root_height_max": max(ys),
                "active_channels": active,
            },
        }

    def _tool_audit_motion(self, args: dict[str, Any]) -> dict[str, Any]:
        motion, receipts, label = self._read_motion_source(args["motion_path"], args.get("entry_name"))
        dpc = None
        if args.get("dpc_path"):
            dpc, d_rec, _ = self._read_dpc_source(args["dpc_path"], args.get("dpc_entry"))
            receipts.update(d_rec)
        report = audit_motion(
            motion,
            dpc=dpc,
            max_frames=int(args.get("max_frames", 1024)),
            pop_angle_deg=float(args.get("pop_angle_deg", 90.0)),
            pop_root_dist=float(args.get("pop_root_dist", 250.0)),
            check_loop_seam=bool(args.get("check_loop_seam", False)),
            receipts=receipts,
        )
        job_id, job_dir = self._new_job_dir("audit_motion")
        report_path = job_dir / "report.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        r_sha, r_size = sha256_file(report_path)
        result = {
            "status": "passed",
            "job_id": job_id,
            "job_directory": str(job_dir),
            "source": label,
            "inputs": receipts,
            "audit": report,
            "report": {"path": str(report_path), "sha256": r_sha, "size": r_size},
        }
        result["receipt"] = self._write_job_receipt(job_dir, result)
        return result

    def _tool_export_obj(self, args: dict[str, Any]) -> dict[str, Any]:
        dpc, receipts, label = self._read_dpc_source(args["dpc_path"], args.get("entry_name"))
        tpc = None
        if args.get("tpc_path"):
            tpc, t_rec, _ = self._read_tpc_source(args["tpc_path"], args.get("tpc_entry"))
            receipts.update(t_rec)
        pose = None
        if args.get("motion_path"):
            motion, m_rec, _ = self._read_motion_source(args["motion_path"], args.get("motion_entry"))
            receipts.update(m_rec)
            pose = motion.pose_at_frame(int(args.get("frame", 0)))

        job_id, job_dir = self._new_job_dir("export_obj")
        out_path = job_dir / f"{_safe_stem(Path(label).stem)}.obj"
        export_info = export_obj(
            dpc,
            out_path,
            tpc=tpc,
            pose=pose,
            inside=bool(args.get("inside_zones", True)),
            source_name=label,
        )
        output_receipts = [
            make_receipt(Path(f).name, path=Path(f)) for f in export_info["written_files"]
        ]
        result = {
            "status": "passed",
            "job_id": job_id,
            "job_directory": str(job_dir),
            "inputs": receipts,
            "export": {k: v for k, v in export_info.items() if k != "written_files"},
            "outputs": output_receipts,
        }
        result["receipt"] = self._write_job_receipt(job_dir, result)
        return result

    def _tool_export_gltf(self, args: dict[str, Any]) -> dict[str, Any]:
        dpc, receipts, label = self._read_dpc_source(args["dpc_path"], args.get("entry_name"))
        tpc = None
        if args.get("tpc_path"):
            tpc, t_rec, _ = self._read_tpc_source(args["tpc_path"], args.get("tpc_entry"))
            receipts.update(t_rec)
        motion = None
        if args.get("motion_path"):
            motion, m_rec, _ = self._read_motion_source(args["motion_path"], args.get("motion_entry"))
            receipts.update(m_rec)

        fmt = str(args.get("format", "glb")).lower()
        if fmt not in ("glb", "gltf"):
            raise ValueError(f"Unsupported glTF format {fmt!r}")
        job_id, job_dir = self._new_job_dir("export_gltf")
        out_path = job_dir / f"{_safe_stem(Path(label).stem)}.{fmt}"
        export_info = export_gltf(
            dpc,
            out_path,
            tpc=tpc,
            motion=motion,
            inside=bool(args.get("inside_zones", True)),
            unit_scale=float(args.get("unit_scale", 1.0 / 32.0)),
            source_name=label,
        )
        out_rec = make_receipt(out_path.name, path=out_path)
        result = {
            "status": "passed",
            "job_id": job_id,
            "job_directory": str(job_dir),
            "inputs": receipts,
            "export": export_info,
            "outputs": [out_rec],
        }
        result["receipt"] = self._write_job_receipt(job_dir, result)
        return result

    def _tool_export_bvh(self, args: dict[str, Any]) -> dict[str, Any]:
        motion, receipts, m_label = self._read_motion_source(args["motion_path"], args.get("entry_name"))
        dpc, d_rec, _d_label = self._read_dpc_source(args["dpc_path"], args.get("dpc_entry"))
        receipts.update(d_rec)
        bones = extract_skeleton(dpc)
        if not bones or bones[0].bone != 1:
            raise ValueError("Target .dpc has no valid marine skeleton starting at bone 1")

        job_id, job_dir = self._new_job_dir("export_bvh")
        out_path = job_dir / f"{_safe_stem(Path(m_label).stem)}.bvh"
        export_bvh(motion, bones, out_path)
        out_rec = make_receipt(out_path.name, path=out_path)
        result = {
            "status": "passed",
            "job_id": job_id,
            "job_directory": str(job_dir),
            "inputs": receipts,
            "export": {
                "output_path": str(out_path),
                "frames": motion.frame_count,
                "bones": len(bones),
            },
            "outputs": [out_rec],
        }
        result["receipt"] = self._write_job_receipt(job_dir, result)
        return result

    def _tool_validate_package(self, args: dict[str, Any]) -> dict[str, Any]:
        if args.get("extension_zip"):
            zp = self.resolve_input(args["extension_zip"], allowed_suffixes=(".zip",))
            validation = validate_extension_zip(zp)
            return {
                "status": "passed" if validation["valid"] else "validation_failed",
                "kind": "blender_extension",
                "validation": validation,
            }

        if not args.get("dpc_path"):
            raise ValueError("Provide either extension_zip or dpc_path to validate_package")

        dpc, receipts, _ = self._read_dpc_source(args["dpc_path"], args.get("dpc_entry"))
        tpc = None
        if args.get("tpc_path"):
            tpc, t_rec, _ = self._read_tpc_source(args["tpc_path"], args.get("tpc_entry"))
            receipts.update(t_rec)
        motion = None
        if args.get("motion_path"):
            motion, m_rec, _ = self._read_motion_source(args["motion_path"], args.get("motion_entry"))
            receipts.update(m_rec)

        sections: dict[str, Any] = {
            "dpc": audit_dpc(dpc, tpc=tpc, target=args.get("target", "retail_env"), receipts=receipts),
        }
        if tpc is not None:
            sections["tpc"] = audit_tpc(tpc, dpc=dpc, receipts=receipts)
        if motion is not None:
            sections["motion"] = audit_motion(motion, dpc=dpc, receipts=receipts)

        statuses = {k: v["status"] for k, v in sections.items()}
        overall = (
            "over_limits"
            if any(s in ("over_limits", "incompatible") for s in statuses.values())
            else ("review" if any(s == "review" for s in statuses.values()) else "within_limits")
        )
        job_id, job_dir = self._new_job_dir("validate_package")
        result = {
            "status": "passed",
            "kind": "asset_package",
            "job_id": job_id,
            "job_directory": str(job_dir),
            "overall_verdict": overall,
            "section_statuses": statuses,
            "inputs": receipts,
            "sections": sections,
        }
        result["receipt"] = self._write_job_receipt(job_dir, result)
        return result


# --- JSON-RPC 2.0 / MCP Stdio Transport ---


def handle_jsonrpc_request(service: OutwarsMcpService, msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request and return a response dict (or None for notifications)."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
        return {
            "jsonrpc": "2.0",
            "id": msg.get("id") if isinstance(msg, dict) else None,
            "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request"},
        }

    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}

    # Notifications have no id and require no response.
    if req_id is None and isinstance(method, str) and method.startswith("notifications/"):
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {
                    "name": "blender-outwars-mcp",
                    "version": __version__,
                },
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": service.tool_definitions()},
        }
    if method == "tools/call":
        if not isinstance(params, dict) or not isinstance(params.get("name"), str):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "tools/call requires string 'name'"},
            }
        tool_name = params["name"]
        tool_args = params.get("arguments") or {}
        try:
            payload = service.call_tool(tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {"type": "text", "text": json.dumps(payload, indent=2, sort_keys=False)}
                    ],
                    "structuredContent": payload,
                    "isError": False,
                },
            }
        except PathSandboxError as exc:
            err_payload = {"status": "sandbox_rejected", "error": str(exc)}
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(err_payload)}],
                    "structuredContent": err_payload,
                    "isError": True,
                },
            }
        except (KeyError, ValueError, OSError) as exc:
            err_payload = {"status": "tool_error", "error": str(exc)}
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(err_payload)}],
                    "structuredContent": err_payload,
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method!r}"},
    }


def _read_exact_bytes(stream: Any, byte_count: int) -> bytes:
    """Read exactly `byte_count` UTF-8 bytes from a binary stream (handling short reads)."""
    chunks = bytearray()
    remaining = byte_count
    while remaining > 0:
        part = stream.read(remaining)
        if not part:
            break
        chunks.extend(part)
        remaining -= len(part)
    return bytes(chunks)


def _read_exact_utf8_text(stream: Any, byte_count: int) -> str:
    """Read characters whose UTF-8 encoding sums to `byte_count` bytes from a pure text stream."""
    out: list[str] = []
    seen = 0
    while seen < byte_count:
        ch = stream.read(1)
        if not ch:
            break
        out.append(ch)
        seen += len(ch.encode("utf-8"))
    return "".join(out)


def serve_stdio(service: OutwarsMcpService, stdin=None, stdout=None) -> int:
    """Run the JSON-RPC 2.0 / MCP stdio message loop.

    Supports both newline-delimited JSON-RPC 2.0 AND byte-exact UTF-8
    `Content-Length:` framed JSON-RPC messages (reading binary `stdin.buffer`
    when present so multi-byte UTF-8 payloads never miscount length).
    """
    inp = stdin if stdin is not None else sys.stdin
    out = stdout if stdout is not None else sys.stdout
    bin_in = getattr(inp, "buffer", None)
    bin_out = getattr(out, "buffer", None)

    while True:
        if bin_in is not None:
            raw_line = bin_in.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace")
        else:
            line = inp.readline()
            if not line:
                break

        stripped = line.strip()
        if not stripped:
            continue

        if stripped.lower().startswith("content-length:"):
            length = int(stripped.split(":", 1)[1].strip())
            while True:
                if bin_in is not None:
                    hdr_raw = bin_in.readline()
                    if not hdr_raw or hdr_raw.strip() == b"":
                        break
                else:
                    hdr = inp.readline()
                    if not hdr or hdr.strip() == "":
                        break
            if bin_in is not None:
                raw_json = _read_exact_bytes(bin_in, length).decode("utf-8")
            else:
                raw_json = _read_exact_utf8_text(inp, length)
            use_content_length = True
        else:
            raw_json = stripped
            use_content_length = False

        try:
            msg = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            resp: dict[str, Any] | None = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
        else:
            resp = handle_jsonrpc_request(service, msg)

        if resp is not None:
            encoded_bytes = json.dumps(resp, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            if use_content_length:
                frame = f"Content-Length: {len(encoded_bytes)}\r\n\r\n".encode("ascii") + encoded_bytes
            else:
                frame = encoded_bytes + b"\n"
            if bin_out is not None:
                bin_out.write(frame)
                bin_out.flush()
            else:
                out.write(frame.decode("utf-8"))
                out.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="blender-outwars-mcp",
        description="Local stdio MCP companion server for Blender Outwars.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="JSON config file with allowed_roots, job_root, and optional max_input_bytes",
    )
    parser.add_argument(
        "--allow-root",
        action="append",
        dest="allow_roots",
        default=[],
        help="Allowlisted input root directory (may be passed multiple times)",
    )
    parser.add_argument(
        "--job-root",
        type=Path,
        default=None,
        help="Writable directory for isolated job outputs and SHA-256 receipts",
    )
    parser.add_argument(
        "--max-input-bytes",
        type=int,
        default=MAX_INPUT_BYTES,
    )
    args = parser.parse_args(argv)

    allowed_roots: list[str] = list(args.allow_roots)
    job_root: Path | None = args.job_root
    max_bytes = args.max_input_bytes

    if args.config is not None:
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        allowed_roots.extend(cfg.get("allowed_roots", []))
        if job_root is None and cfg.get("job_root"):
            job_root = Path(cfg["job_root"])
        if "max_input_bytes" in cfg:
            max_bytes = int(cfg["max_input_bytes"])

    env_roots = os.environ.get("BLENDER_OUTWARS_ALLOW_ROOTS")
    if env_roots:
        allowed_roots.extend([r for r in env_roots.split(os.pathsep) if r])

    if job_root is None:
        job_root = Path(tempfile.gettempdir()) / "blender-outwars-mcp-jobs"

    if not allowed_roots:
        parser.error("Specify at least one --allow-root or --config with allowed_roots")

    service = OutwarsMcpService(
        allowed_roots=allowed_roots,
        job_root=job_root,
        max_input_bytes=max_bytes,
    )
    return serve_stdio(service)


if __name__ == "__main__":
    raise SystemExit(main())
