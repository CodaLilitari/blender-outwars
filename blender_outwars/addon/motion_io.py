# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 4.2+ `bpy` Armature & Action import/export for Outwars `.MC` / `motion.ff`.

Math notes:
- Outwars `angles_to_rotation_matrix(ax, ay, az)` applies `Rz(-az) @ Rx(-ax) @ Ry(-ay)`
  in Y-up skeleton space below the bone-0 fixer node.
- In Blender, `Euler((rx, ry, rz), 'YXZ')` multiplies as `Rz(rz) @ Rx(rx) @ Ry(ry)`, so
  `pb.rotation_mode = 'YXZ'` with `(-ax_rad, -ay_rad, -az_rad)` reproduces Outwars's
  rotation matrix to machine precision (`~1e-16`), provided edit bones remain axis-aligned
  along `+Y` with `roll = 0.0` (matching Blender's BVH importer).
- The Armature object itself receives the bone-0 fixer's accumulated world transform
  (`fixer_rotation`, `fixer_translation * unit_scale`, `fixer_scale`), aligning the rig
  in exact Z-up world position, orientation, and scale with `dpc_io.py`'s imported meshes.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from ..core.dpc import parse_dpc
from ..core.ff import FfArchive
from ..core.gltf import _mat3_to_quat_xyzw
from ..core.motion import (
    MC_VECTORS,
    MotionFile,
    ROOT_Y_OFFSET,
    SkeletonBone,
    extract_skeleton_info,
    parse_mc,
    write_mc,
)

# Exact Blender rotation mode matching Outwars `Rz(-z) @ Rx(-x) @ Ry(-y)`.
BLENDER_EULER_ORDER = "YXZ"


def blender_yxz_to_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """Reference 3x3 rotation matrix for Blender `Euler((rx, ry, rz), 'YXZ') = Rz(rz) @ Rx(rx) @ Ry(ry)`."""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rx_m = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry_m = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz_m = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz_m @ rx_m @ ry_m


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
    skel_info = extract_skeleton_info(dpc)
    if skel_info is None or not skel_info.bones:
        raise ValueError(f"{dp.name} has no marine bone hierarchy (no bone-0 fixer)")
    bones = skel_info.bones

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
    arm_obj["outwars_fixer_scale"] = float(skel_info.fixer_scale)

    # Align the Armature object to Z-up + fixer world transform matching `dpc_io.py`.
    f_trans = skel_info.fixer_translation * unit_scale
    f_scale = float(skel_info.fixer_scale)
    qx, qy, qz, qw = _mat3_to_quat_xyzw(skel_info.fixer_rotation)
    if hasattr(arm_obj, "location"):
        arm_obj.location = (float(f_trans[0]), float(f_trans[1]), float(f_trans[2]))
    if hasattr(arm_obj, "rotation_mode"):
        arm_obj.rotation_mode = "QUATERNION"
    if hasattr(arm_obj, "rotation_quaternion"):
        # Blender quaternion order is (w, x, y, z)
        arm_obj.rotation_quaternion = (qw, qx, qy, qz)
    if hasattr(arm_obj, "scale"):
        arm_obj.scale = (f_scale, f_scale, f_scale)
    if hasattr(arm_obj, "matrix_world"):
        mat4 = np.eye(4, dtype=np.float64)
        mat4[:3, :3] = skel_info.fixer_rotation * f_scale
        mat4[:3, 3] = f_trans
        arm_obj.matrix_world = mat4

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

        # Keep every edit bone strictly axis-aligned along +Y (roll = 0) so each bone's
        # local rest basis is identity (X, Y, Z) and YXZ pose rotations match Outwars exactly!
        kids = by_parent.get(sb.bone, [])
        if kids:
            child_len = float(np.linalg.norm(np.array(kids[0].offset, dtype=np.float64) * unit_scale))
            bone_len = max(0.05, child_len)
        else:
            bone_len = max(0.05, 100.0 * unit_scale)
        eb.head = (float(head[0]), float(head[1]), float(head[2]))
        eb.tail = (float(head[0]), float(head[1] + bone_len), float(head[2]))
        if hasattr(eb, "roll"):
            eb.roll = 0.0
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
        pb.rotation_mode = BLENDER_EULER_ORDER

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
        "euler_order": BLENDER_EULER_ORDER,
        "fixer_scale": f_scale,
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

    scale = float(
        unit_scale if unit_scale is not None else armature_obj.get("outwars_unit_scale", 1.0 / 32.0)
    )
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
                if getattr(pb, "rotation_mode", BLENDER_EULER_ORDER) != BLENDER_EULER_ORDER and hasattr(
                    eul, "to_matrix"
                ):
                    eul = eul.to_matrix().to_euler(BLENDER_EULER_ORDER)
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
