# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 4.2+ `bpy` Armature & Action import/export for Outwars `.MC` / `motion.ff`."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from ..core.dpc import parse_dpc
from ..core.ff import FfArchive
from ..core.motion import (
    MC_VECTORS,
    MotionFile,
    ROOT_Y_OFFSET,
    SkeletonBone,
    extract_skeleton,
    parse_mc,
    write_mc,
)


def _require_bpy():
    try:
        import bpy  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Blender's `bpy` module is required for Armature/Action import/export."
        ) from exc
    return bpy


def import_motion_to_blender(
    context: Any,
    motion_path: str | Path,
    dpc_path: str | Path,
    *,
    entry_name: str | None = None,
    unit_scale: float = 1.0 / 32.0,
) -> dict[str, Any]:
    """Build a Blender Armature from `dpc_path` and load `.MC` keyframes as an Action."""
    bpy = _require_bpy()
    dp = Path(dpc_path)
    dpc = parse_dpc(dp.read_bytes())
    bones = extract_skeleton(dpc)
    if not bones:
        raise ValueError(f"{dp.name} has no marine bone hierarchy (no bone-0 fixer)")

    mp = Path(motion_path)
    if mp.suffix.lower() == ".ff":
        if not entry_name:
            raise ValueError("Specify entry_name when importing a motion from motion.ff")
        arc = FfArchive.from_file(mp)
        motion = parse_mc(arc.read_entry(entry_name), source_name=entry_name)
    else:
        motion = parse_mc(mp.read_bytes(), source_name=mp.name)

    arm_name = f"OW_Rig_{dp.stem}"
    arm_data = bpy.data.armatures.new(arm_name)
    arm_obj = bpy.data.objects.new(arm_name, arm_data)
    arm_obj["outwars_unit_scale"] = float(unit_scale)
    context.scene.collection.objects.link(arm_obj)
    context.view_layer.objects.active = arm_obj

    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones: dict[int, Any] = {}
    world_heads: dict[int, np.ndarray] = {}
    by_parent: dict[int, list[SkeletonBone]] = {}
    for sb in bones:
        by_parent.setdefault(sb.parent, []).append(sb)

    for sb in bones:
        eb = arm_data.edit_bones.new(f"bone{sb.bone}")
        eb["outwars_bone"] = int(sb.bone)
        off = np.array(sb.offset, dtype=np.float64) * unit_scale
        if sb.parent == 0:
            head = np.zeros(3, dtype=np.float64)
        else:
            head = world_heads[sb.parent] + off
            eb.parent = edit_bones[sb.parent]
        world_heads[sb.bone] = head
        kids = by_parent.get(sb.bone, [])
        if kids:
            first_child_off = np.array(kids[0].offset, dtype=np.float64) * unit_scale
            tail = head + (first_child_off if np.linalg.norm(first_child_off) > 1e-4 else np.array([0.0, 0.25, 0.0]))
        else:
            tail = head + np.array([0.0, 0.25, 0.0])
        eb.head = tuple(float(c) for c in head)
        eb.tail = tuple(float(c) for c in tail)
        edit_bones[sb.bone] = eb

    bpy.ops.object.mode_set(mode="POSE")
    action_name = Path(motion.source_name).stem
    action = bpy.data.actions.new(name=action_name)
    arm_obj.animation_data_create()
    arm_obj.animation_data.action = action

    rad_per_step = (2.0 * math.pi) / 4096.0
    root_bone_name = f"bone{bones[0].bone}"

    for sb in bones:
        pb = arm_obj.pose.bones[f"bone{sb.bone}"]
        pb.rotation_mode = "ZXY"

    for f in range(motion.frame_count):
        frame_num = f + 1
        rx, ry, rz = motion.root_position(f)
        pb_root = arm_obj.pose.bones[root_bone_name]
        pb_root.location = (rx * unit_scale, ry * unit_scale, rz * unit_scale)
        pb_root.keyframe_insert(data_path="location", frame=frame_num)

        for sb in bones:
            ax, ay, az = (int(v) for v in motion.frames[f, sb.bone])
            pb = arm_obj.pose.bones[f"bone{sb.bone}"]
            pb.rotation_euler = (-ax * rad_per_step, -ay * rad_per_step, -az * rad_per_step)
            pb.keyframe_insert(data_path="rotation_euler", frame=frame_num)

    bpy.ops.object.mode_set(mode="OBJECT")
    return {
        "armature": arm_obj.name,
        "action": action.name,
        "bones": len(bones),
        "frames": motion.frame_count,
    }


def export_blender_action_to_mc(
    context: Any,
    armature_obj: Any,
    out_path: str | Path,
    *,
    frame_start: int | None = None,
    frame_end: int | None = None,
    unit_scale: float | None = None,
) -> dict[str, Any]:
    """Sample a Blender Armature's active Action across frames and write a `.MC` file."""
    if armature_obj is None or getattr(armature_obj, "type", None) != "ARMATURE":
        raise ValueError("Select an ARMATURE object to export a .mc animation")

    scale = float(unit_scale if unit_scale is not None else armature_obj.get("outwars_unit_scale", 1.0 / 32.0))
    inv_scale = 1.0 / scale if scale else 1.0
    f0 = int(frame_start if frame_start is not None else context.scene.frame_start)
    f1 = int(frame_end if frame_end is not None else context.scene.frame_end)
    if f1 < f0:
        raise ValueError(f"Invalid frame range {f0}..{f1}")

    frame_count = f1 - f0 + 1
    frames = np.zeros((frame_count, MC_VECTORS, 3), dtype="<i2")
    steps_per_rad = 4096.0 / (2.0 * math.pi)

    def to_4096(rad_val: float) -> int:
        raw = int(round(-rad_val * steps_per_rad))
        return ((raw + 2048) % 4096) - 2048

    orig_frame = context.scene.frame_current
    try:
        for idx, f_num in enumerate(range(f0, f1 + 1)):
            context.scene.frame_set(f_num)
            for pb in armature_obj.pose.bones:
                if not pb.name.lower().startswith("bone") or not pb.name[4:].isdigit():
                    continue
                bone_id = int(pb.name[4:])
                if not (1 <= bone_id < MC_VECTORS):
                    continue
                if bone_id == 1:
                    loc = pb.location
                    rx = int(round(loc[0] * inv_scale))
                    ry_loaded = int(round(loc[1] * inv_scale))
                    ry_raw = int(round(ry_loaded - ROOT_Y_OFFSET))
                    if int(ry_raw + ROOT_Y_OFFSET) < ry_loaded:
                        ry_raw += 1
                    elif int(ry_raw + ROOT_Y_OFFSET) > ry_loaded:
                        ry_raw -= 1
                    rz = int(round(loc[2] * inv_scale))
                    frames[idx, 0] = (
                        max(-32768, min(32767, rx)),
                        max(-32768, min(32767, ry_raw)),
                        max(-32768, min(32767, rz)),
                    )
                eul = pb.rotation_euler
                frames[idx, bone_id] = (
                    to_4096(float(eul[0])),
                    to_4096(float(eul[1])),
                    to_4096(float(eul[2])),
                )
    finally:
        context.scene.frame_set(orig_frame)

    motion = MotionFile(frames=frames, source_name=Path(out_path).name)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(write_mc(motion))
    return {
        "mc_path": str(out),
        "frames": frame_count,
        "bytes": out.stat().st_size,
    }
