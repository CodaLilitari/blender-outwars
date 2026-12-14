# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone Python + NumPy audit for Outwars `.MC` / `motion.ff` marine animations.

Checks frame budget, trailing uncounted bytes (e.g. `fstand2.mc`), shortest-arc
frame-to-frame angle pops, root-translation jumps, loop-seam discontinuities,
root height bounds, and skeleton-bone binding against an optional `.DPC` unit model.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..core.dpc import DpcFile, parse_dpc
from ..core.ff import FfArchive
from ..core.motion import (
    MC_CHANNELS,
    MC_VECTORS,
    MotionFile,
    ROOT_Y_OFFSET,
    STOCK_UNUSED_CHANNELS,
    extract_skeleton,
    parse_mc,
)
from .common import AUDIT_SCHEMA, DETAIL_LIMIT, FindingCollector, make_receipt, runtime_metadata

DEFAULT_MAX_FRAMES = 1024


def audit_motion(
    motion: MotionFile,
    *,
    dpc: DpcFile | None = None,
    max_frames: int = DEFAULT_MAX_FRAMES,
    pop_angle_deg: float = 90.0,
    pop_root_dist: float = 250.0,
    check_loop_seam: bool = False,
    receipts: dict[str, Any] | None = None,
    detail_limit: int = DETAIL_LIMIT,
) -> dict[str, Any]:
    """Audit a decoded `MotionFile` (and optional `.DPC` marine skeleton)."""
    fc = FindingCollector(detail_limit=detail_limit)
    limits = {
        "max_frames": max_frames,
        "channels": MC_CHANNELS,
        "pop_angle_deg": pop_angle_deg,
        "pop_root_dist": pop_root_dist,
    }

    f_cnt = motion.frame_count
    if f_cnt == 0:
        fc.add("empty_motion", "error", "Motion clip contains 0 frames")
    elif f_cnt > max_frames:
        fc.add(
            "frame_budget_exceeded",
            "error",
            f"Motion has {f_cnt} frames (limit {max_frames})",
            frames=f_cnt,
            limit=max_frames,
        )

    if motion.extra_bytes:
        fc.add(
            "trailing_extra_bytes",
            "info",
            f"Motion file has {len(motion.extra_bytes)} trailing uncounted bytes after frame {f_cnt}",
            extra_bytes=len(motion.extra_bytes),
        )

    root_min_y = root_max_y = 0
    root_moves_sideways = False
    max_angle_step_deg = 0.0
    max_root_step = 0.0
    active_channels: list[int] = []

    if f_cnt > 0:
        roots = np.array([motion.root_position(f) for f in range(f_cnt)], dtype=np.float64)
        root_min_y = int(roots[:, 1].min())
        root_max_y = int(roots[:, 1].max())
        root_moves_sideways = bool(np.any(motion.frames[:, 0, 0] != 0) or np.any(motion.frames[:, 0, 2] != 0))

        rot_arr = motion.frames[:, 1:MC_VECTORS, :].astype(np.int32)  # (F, 18, 3)
        for ch_idx in range(MC_CHANNELS):
            if np.any(rot_arr[:, ch_idx, :] != 0):
                active_channels.append(ch_idx + 1)

        if f_cnt > 1:
            # Vectorized shortest-arc angular deltas in 4096-step units -> degrees
            raw_delta = rot_arr[1:] - rot_arr[:-1]
            wrapped = ((raw_delta + 2048) % 4096) - 2048
            deg_delta = np.abs(wrapped) * (360.0 / 4096.0)
            max_angle_step_deg = float(deg_delta.max())

            pop_frames, pop_ch, pop_axis = np.where(deg_delta >= pop_angle_deg)
            for pf, pc, pa in zip(pop_frames.tolist(), pop_ch.tolist(), pop_axis.tolist()):
                val = float(deg_delta[pf, pc, pa])
                fc.add(
                    "angle_pop",
                    "warning",
                    f"Channel {pc + 1} axis {'XYZ'[pa]} jumps {val:.1f} deg at frame {pf}->{pf + 1}",
                    frame=pf,
                    channel=pc + 1,
                    axis="XYZ"[pa],
                    delta_deg=round(val, 2),
                )

            root_steps = np.linalg.norm(roots[1:] - roots[:-1], axis=1)
            max_root_step = float(root_steps.max())
            for pf in np.where(root_steps >= pop_root_dist)[0].tolist():
                dist = float(root_steps[pf])
                fc.add(
                    "root_jump",
                    "warning",
                    f"Root position jumps {dist:.1f} units at frame {pf}->{pf + 1}",
                    frame=pf,
                    distance=round(dist, 2),
                )

            if check_loop_seam:
                seam_raw = rot_arr[0] - rot_arr[-1]
                seam_deg = np.abs(((seam_raw + 2048) % 4096) - 2048) * (360.0 / 4096.0)
                if float(seam_deg.max()) >= pop_angle_deg:
                    fc.add(
                        "loop_seam_angle_pop",
                        "warning",
                        f"Loop seam frame {f_cnt - 1}->0 jumps {float(seam_deg.max()):.1f} deg",
                        delta_deg=round(float(seam_deg.max()), 2),
                    )
                seam_root = float(np.linalg.norm(roots[0] - roots[-1]))
                if seam_root >= pop_root_dist:
                    fc.add(
                        "loop_seam_root_jump",
                        "warning",
                        f"Loop seam root position jumps {seam_root:.1f} units",
                        distance=round(seam_root, 2),
                    )

    binding_summary: dict[str, Any] | None = None
    if dpc is not None:
        skel = extract_skeleton(dpc)
        skel_bones = [sb.bone for sb in skel]
        skel_set = set(skel_bones)
        if not skel_bones:
            fc.add(
                "missing_skeleton",
                "error",
                "Target .dpc has no bone-0 fixer / bone hierarchy to bind motion channels",
            )
        elif skel_bones[0] != 1:
            fc.add(
                "missing_root_bone",
                "error",
                f"Target .dpc skeleton starts at bone {skel_bones[0]}, expected bone 1",
                first_bone=skel_bones[0],
            )
        dropped_active = [c for c in active_channels if c not in skel_set]
        unexpected_dropped = [c for c in dropped_active if c not in STOCK_UNUSED_CHANNELS]
        for ch in unexpected_dropped:
            fc.add(
                "unmapped_active_channel",
                "warning",
                f"Active motion channel {ch} has no matching bone in target .dpc",
                channel=ch,
            )
        binding_summary = {
            "skeleton_bones": skel_bones,
            "skeleton_bone_count": len(skel_bones),
            "active_channels": active_channels,
            "dropped_active_channels": dropped_active,
            "unexpected_dropped_channels": unexpected_dropped,
        }

    if fc.has_errors():
        status = "incompatible"
    elif fc.has_warnings():
        status = "review"
    else:
        status = "consistent"

    return {
        "schema": AUDIT_SCHEMA,
        "kind": "motion",
        "status": status,
        "runtime": runtime_metadata(),
        "receipts": receipts or {},
        "limits": limits,
        "summary": {
            "source_name": motion.source_name,
            "frame_count": f_cnt,
            "extra_bytes": len(motion.extra_bytes),
            "root_y_offset": ROOT_Y_OFFSET,
            "root_height_min": root_min_y,
            "root_height_max": root_max_y,
            "root_moves_sideways": root_moves_sideways,
            "active_channels": active_channels,
            "max_angle_step_deg": round(max_angle_step_deg, 3),
            "max_root_step": round(max_root_step, 3),
            "binding": binding_summary,
        },
        "severity_counts": dict(fc.severity_counts),
        "issue_counts": dict(sorted(fc.issue_counts.items())),
        "findings": fc.findings,
        "findings_truncated": fc.truncated,
        "warnings": fc.summary_warnings(),
    }


def audit_motion_file(
    mc_path: str | Path,
    *,
    dpc_path: str | Path | None = None,
    entry_name: str | None = None,
    max_frames: int = DEFAULT_MAX_FRAMES,
    pop_angle_deg: float = 90.0,
    pop_root_dist: float = 250.0,
    check_loop_seam: bool = False,
) -> dict[str, Any]:
    """Audit a standalone `.MC` file or a named `.MC` entry inside `motion.ff`."""
    mp = Path(mc_path)
    raw = mp.read_bytes()
    receipts: dict[str, Any] = {}
    if mp.suffix.lower() == ".ff":
        if not entry_name:
            raise ValueError("entry_name is required when auditing a .mc inside a .ff archive")
        arc = FfArchive.from_bytes(raw, source_name=mp.name)
        mc_bytes = arc.read_entry(entry_name)
        motion = parse_mc(mc_bytes, source_name=entry_name)
        receipts["archive"] = make_receipt("motion_ff", path=mp, data=raw)
        receipts["motion"] = make_receipt(entry_name, data=mc_bytes)
    else:
        motion = parse_mc(raw, source_name=mp.name)
        receipts["motion"] = make_receipt("motion", path=mp, data=raw)

    dpc: DpcFile | None = None
    if dpc_path is not None:
        dp = Path(dpc_path)
        dpc_bytes = dp.read_bytes()
        dpc = parse_dpc(dpc_bytes)
        receipts["dpc"] = make_receipt("dpc", path=dp, data=dpc_bytes)

    return audit_motion(
        motion,
        dpc=dpc,
        max_frames=max_frames,
        pop_angle_deg=pop_angle_deg,
        pop_root_dist=pop_root_dist,
        check_loop_seam=check_loop_seam,
        receipts=receipts,
    )
