# SPDX-License-Identifier: GPL-3.0-or-later
"""Outwars `.MC` motion / `motion.ff` skeleton & animation reader, writer, and BVH codec.

Follows `motion_read_named` (`0x415CD8`), `motion_channel_sample` (`0x415134`),
`motion_apply` (`0x4159AC`), and `skeleton_bind` (`0x414C20`):
- Binary `.MC` layout:
  - `u32 frame_count`
  - For each frame: 19 vectors of `(i16 x, i16 y, i16 z, u16 pad)`.
  - Padding in retail files is `0xBFF7` (little-endian bytes `F7 BF`).
  - Vector 0: root position (`y` shifted by `ROOT_Y_OFFSET = -578.56`, truncated toward 0 on load).
  - Vectors 1..18: per-bone Euler angles in 4096ths of a turn.
- Marine skeletons (`.dpc` opcode-5 nodes beneath the bone-0 Y-up->Z-up fixer) use 15 bones:
  `1, 2, 5, 6, 7, 9..18`; channels `3, 4, 8` drive no bone on stock marines.
- BVH conversion:
  - Rotation order is `Zrotation Xrotation Yrotation` with negated angles `(-z, -x, -y)`.
  - Successive keys follow Outwars's shortest-arc wrapping (`[-2048, 2047]`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import struct
from typing import Sequence

import numpy as np

from .dpc import (
    DpcFile,
    OP_ANIMATION,
    OP_LOD,
    OP_MESH,
    OP_SCALE,
    OP_SWITCH,
    OP_TRANSFORM,
    OP_TRANSLATION,
    OP_ZONE,
)
from .ff import FfArchive

MC_VECTORS = 19
MC_CHANNELS = 18
MC_PAD_DEFAULT = 0xBFF7
ROOT_Y_OFFSET = -578.56
DEFAULT_FRAME_TIME = 1.0 / 30.0
STOCK_MARINE_BONES = (1, 2, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18)
STOCK_UNUSED_CHANNELS = (3, 4, 8)


@dataclass(frozen=True)
class SkeletonBone:
    """One bone in a `.DPC` marine skeleton (Y-up BioVision space below bone-0 fixer)."""

    bone: int
    parent: int                         # 0 for root bone (bone 1)
    offset: tuple[float, float, float]  # bind-pose displacement in parent's bind frame
    node_id: int = -1
    bind_rotation: tuple[tuple[float, float, float], ...] = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )

    def bind_rotation_matrix(self) -> np.ndarray:
        return np.array(self.bind_rotation, dtype=np.float64)


@dataclass(frozen=True)
class SkeletonInfo:
    """Full skeleton extraction including the bone-0 fixer's accumulated world transform."""

    fixer_node_id: int
    fixer_rotation: np.ndarray          # float64 (3, 3) accumulated world rotation at bone-0 fixer
    fixer_translation: np.ndarray       # float64 (3,) accumulated world translation at bone-0 fixer
    fixer_scale: float                  # accumulated scale from root_shift / OP_SCALE above fixer
    fixer_shift: int                    # active coordinate shift entering fixer's children
    bones: list[SkeletonBone] = field(default_factory=list)


@dataclass
class MotionFile:
    """Decoded `.MC` animation clip."""

    frames: np.ndarray        # int16 (frame_count, 19, 3)
    extra_bytes: bytes = b""  # e.g. fstand2.mc carries one trailing uncounted frame
    source_name: str = "<memory>"

    @property
    def frame_count(self) -> int:
        return int(self.frames.shape[0])

    @classmethod
    def from_bytes(cls, data: bytes, source_name: str = "<memory>") -> "MotionFile":
        return parse_mc(data, source_name=source_name)

    @classmethod
    def from_file(cls, path: str | Path) -> "MotionFile":
        p = Path(path)
        return parse_mc(p.read_bytes(), source_name=p.name)

    @classmethod
    def from_motion_ff(cls, ff_path: str | Path, entry_name: str) -> "MotionFile":
        arc = FfArchive.from_file(ff_path)
        return parse_mc(arc.read_entry(entry_name), source_name=entry_name)

    def to_bytes(self, *, include_extra: bool = False) -> bytes:
        return write_mc(self, include_extra=include_extra)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.to_bytes())
        return out

    def root_position(self, frame: int) -> tuple[int, int, int]:
        """Root position after load-time `ROOT_Y_OFFSET` adjustment (truncating toward 0)."""
        x, y, z = (int(v) for v in self.frames[frame, 0])
        return (x, int(y + ROOT_Y_OFFSET), z)

    def pose_at_frame(self, frame: int) -> dict[str, object]:
        """Return a pose dict accepted by `dpc.evaluate_instances`."""
        f = frame % self.frame_count if self.frame_count > 0 else 0
        angles = {
            c: tuple(int(v) for v in self.frames[f, c])
            for c in range(1, MC_VECTORS)
        }
        return {"angles": angles, "root": self.root_position(f)}

    def sample_pose(
        self, tick: float, *, ticks_per_frame: float = 2.0, looping: bool = True
    ) -> dict[str, object]:
        """Sample interpolated pose matching `motion_channel_sample` (`0x415134`)."""
        if self.frame_count == 0:
            return {"angles": {}, "root": (0, 0, 0)}
        if self.frame_count == 1 or ticks_per_frame <= 0:
            return self.pose_at_frame(0)

        pos = tick / ticks_per_frame
        f0 = int(pos)
        frac = pos - f0
        if looping:
            f0 %= self.frame_count
            f1 = (f0 + 1) % self.frame_count
        else:
            f0 = max(0, min(self.frame_count - 1, f0))
            f1 = min(self.frame_count - 1, f0 + 1)

        r0 = self.root_position(f0)
        r1 = self.root_position(f1)
        root = tuple(r0[i] + (r1[i] - r0[i]) * frac for i in range(3))
        angles: dict[int, tuple[float, float, float]] = {}
        for c in range(1, MC_VECTORS):
            a0 = self.frames[f0, c]
            a1 = self.frames[f1, c]
            interp = []
            for axis in range(3):
                delta = ((int(a1[axis]) - int(a0[axis]) + 2048) % 4096) - 2048
                val = ((int(a0[axis]) + round(delta * frac) + 2048) % 4096) - 2048
                interp.append(float(val))
            angles[c] = (interp[0], interp[1], interp[2])
        return {"angles": angles, "root": root}


def parse_mc(data: bytes, source_name: str = "<memory>") -> MotionFile:
    """Parse binary `.MC` data into a `MotionFile`."""
    if len(data) < 4:
        raise ValueError("Data too short for a .mc motion file")
    frame_count = struct.unpack_from("<I", data, 0)[0]
    expected = 4 + frame_count * MC_VECTORS * 8
    if len(data) < expected:
        raise ValueError(
            f".mc header declares {frame_count} frames ({expected} bytes), got {len(data)} bytes"
        )
    extra = data[expected:]
    if frame_count == 0:
        frames = np.zeros((0, MC_VECTORS, 3), dtype="<i2")
    else:
        raw = np.frombuffer(
            data, dtype="<i2", count=frame_count * MC_VECTORS * 4, offset=4
        ).reshape((frame_count, MC_VECTORS, 4))
        frames = raw[:, :, :3].copy()
    return MotionFile(frames=frames, extra_bytes=extra, source_name=source_name)


def write_mc(motion: MotionFile, *, include_extra: bool = False) -> bytes:
    """Serialize a `MotionFile` into binary `.MC` bytes."""
    arr = np.asarray(motion.frames, dtype="<i2")
    if arr.ndim != 3 or arr.shape[1:] != (MC_VECTORS, 3):
        raise ValueError(f"Expected frames shape (F, {MC_VECTORS}, 3), got {arr.shape}")
    frame_count = int(arr.shape[0])
    packed = np.empty((frame_count, MC_VECTORS, 4), dtype="<i2")
    packed[:, :, :3] = arr
    packed[:, :, 3] = np.int16(MC_PAD_DEFAULT - 0x10000)
    out = struct.pack("<I", frame_count) + packed.tobytes()
    if include_extra and motion.extra_bytes:
        out += motion.extra_bytes
    return out


def _has_nonzero_bone_descendant(dpc: DpcFile, start_nid: int) -> bool:
    seen: set[int] = set()
    stack = list(dpc.nodes[start_nid].children)
    while stack:
        nid = stack.pop()
        if nid in seen:
            continue
        seen.add(nid)
        n = dpc.nodes[nid]
        if n.opcode == OP_TRANSFORM and n.bone > 0:
            return True
        if n.opcode != OP_MESH:
            stack.extend(n.children)
    return False


def _find_skeleton_fixer(
    dpc: DpcFile,
) -> tuple[int, np.ndarray, np.ndarray, float, int] | None:
    """Locate the `OP_TRANSFORM(bone == 0)` ancestor of the bone hierarchy and its world transform."""
    ident = np.eye(3, dtype=np.float64)
    zero = np.zeros(3, dtype=np.float64)
    stack: list[tuple[int, np.ndarray, np.ndarray, float, int]] = [
        (rid, ident, zero, 1.0, dpc.root_shift) for rid in reversed(dpc.roots)
    ]
    visited: set[int] = set()
    while stack:
        nid, rot, move, scale, shift = stack.pop()
        if nid in visited:
            continue
        visited.add(nid)
        node = dpc.nodes[nid]
        op = node.opcode
        kids = list(node.children) if op != OP_MESH else []
        next_rot = rot
        next_move = move
        next_scale = scale
        next_shift = shift

        if op == OP_LOD and node.lod_bands:
            nearest = min(node.lod_bands, key=lambda b: (b.near, b.far))
            kids = [nearest.child_id]
        elif op == OP_ANIMATION:
            idx = node.anim_frame
            kids = kids[idx : idx + 1] if 0 <= idx < len(kids) else []
        elif op == OP_SWITCH:
            idx = node.switch_state
            kids = kids[idx : idx + 1] if 0 <= idx < len(kids) else []
        elif op == OP_ZONE:
            kids = kids[1:2]
        elif op == OP_SCALE:
            next_scale = scale * (2.0 ** (shift - node.scale_shift))
            next_shift = node.scale_shift
        elif op == OP_TRANSLATION:
            t = np.array(node.translation, dtype=np.float64)
            next_move = move + scale * (rot @ t)
        elif op == OP_TRANSFORM:
            local = node.rotation_matrix()
            t = np.array(node.translation, dtype=np.float64)
            next_move = move + scale * (rot @ t)
            next_rot = rot @ local
            if node.bone == 0 and _has_nonzero_bone_descendant(dpc, nid):
                return (nid, next_rot, next_move, next_scale, next_shift)
            if node.bone > 0:
                # Skeleton with no bone-0 fixer above it: treat parent world transform as fixer.
                return (-1, rot, move, scale, shift)

        for cid in reversed(kids):
            stack.append((cid, next_rot, next_move, next_scale, next_shift))
    return None


def extract_skeleton_info(dpc: DpcFile) -> SkeletonInfo | None:
    """Extract the marine skeleton AND its bone-0 fixer's accumulated world transform.

    Handles `OP_SCALE` (e.g. `scale_shift=8` -> `0.125` on stock marines) and
    `OP_TRANSFORM(bone=0)` orientation fixers sitting above `bone1`.
    """
    found = _find_skeleton_fixer(dpc)
    if found is None:
        return None
    fixer_nid, fixer_rot, fixer_trans, fixer_scale, fixer_shift = found

    ident = np.eye(3, dtype=np.float64)
    zero = np.zeros(3, dtype=np.float64)
    start_nodes = dpc.nodes[fixer_nid].children if fixer_nid >= 0 else dpc.roots
    stack: list[tuple[int, np.ndarray, np.ndarray, float, int, int]] = [
        (cid, ident, zero, 1.0, fixer_shift, 0) for cid in reversed(start_nodes)
    ]
    bones_world: dict[int, tuple[int, np.ndarray, np.ndarray, float, int]] = {}
    order: list[int] = []

    while stack:
        nid, rot, move, scale, shift, parent_bone = stack.pop()
        node = dpc.nodes[nid]
        op = node.opcode
        kids = list(node.children) if op != OP_MESH else []
        next_rot = rot
        next_move = move
        next_scale = scale
        next_shift = shift
        next_parent = parent_bone

        if op == OP_LOD and node.lod_bands:
            nearest = min(node.lod_bands, key=lambda b: (b.near, b.far))
            kids = [nearest.child_id]
        elif op == OP_ANIMATION:
            idx = node.anim_frame
            kids = kids[idx : idx + 1] if 0 <= idx < len(kids) else []
        elif op == OP_SWITCH:
            idx = node.switch_state
            kids = kids[idx : idx + 1] if 0 <= idx < len(kids) else []
        elif op == OP_ZONE:
            kids = kids[1:2]
        elif op == OP_SCALE:
            next_scale = scale * (2.0 ** (shift - node.scale_shift))
            next_shift = node.scale_shift
        elif op == OP_TRANSLATION:
            t = np.array(node.translation, dtype=np.float64)
            next_move = move + scale * (rot @ t)
        elif op == OP_TRANSFORM:
            local = node.rotation_matrix()
            t = np.array(node.translation, dtype=np.float64)
            next_move = move + scale * (rot @ t)
            next_rot = rot @ local
            if node.bone > 0:
                if node.bone not in bones_world:
                    bones_world[node.bone] = (parent_bone, next_rot, next_move, next_scale, nid)
                    order.append(node.bone)
                next_parent = node.bone

        for cid in reversed(kids):
            stack.append((cid, next_rot, next_move, next_scale, next_shift, next_parent))

    if not order:
        return None

    bones_list: list[SkeletonBone] = []
    for b in order:
        parent, rot, move, _scale, nid = bones_world[b]
        if parent == 0:
            off = tuple(float(v) for v in move)
            bind_local_rot = rot
        else:
            prot, pmove, pscale = bones_world[parent][1], bones_world[parent][2], bones_world[parent][3]
            delta = (move - pmove) / pscale
            # Use exact linear solve rather than transpose so 4.12 fixed-point
            # rounding in `prot` never drifts child bone translations.
            local_off = np.linalg.solve(prot, delta)
            off = tuple(float(v) for v in local_off)
            bind_local_rot = np.linalg.solve(prot, rot)
        rot_tuple = tuple(tuple(float(v) for v in row) for row in bind_local_rot)
        bones_list.append(
            SkeletonBone(
                bone=b,
                parent=parent,
                offset=off,
                node_id=nid,
                bind_rotation=rot_tuple,
            )
        )

    return SkeletonInfo(
        fixer_node_id=fixer_nid,
        fixer_rotation=fixer_rot,
        fixer_translation=fixer_trans,
        fixer_scale=fixer_scale,
        fixer_shift=fixer_shift,
        bones=bones_list,
    )


def extract_skeleton(dpc: DpcFile) -> list[SkeletonBone]:
    """Extract the marine skeleton hierarchy below the bone-0 Y-up->Z-up fixer node.

    Returns `[SkeletonBone(bone, parent, offset, node_id, bind_rotation), ...]`
    in hierarchy order with bone 1 first, matching `tools/mc_tool.py:skeleton`.
    """
    info = extract_skeleton_info(dpc)
    return info.bones if info is not None else []


def export_bvh_text(
    motion: MotionFile,
    bones: Sequence[SkeletonBone],
    *,
    frame_time: float = DEFAULT_FRAME_TIME,
) -> str:
    """Serialize a `MotionFile` + `SkeletonBone` hierarchy into a BioVision `.BVH` string."""
    if not bones:
        raise ValueError("Cannot export BVH with an empty skeleton")
    by_parent: dict[int, list[SkeletonBone]] = {}
    for sb in bones:
        by_parent.setdefault(sb.parent, []).append(sb)

    lines = ["HIERARCHY"]
    channel_order: list[int] = []

    def emit(sb: SkeletonBone, offset: tuple[float, float, float], depth: int) -> None:
        channel_order.append(sb.bone)
        pad = "\t" * depth
        kind = "ROOT" if depth == 0 else "JOINT"
        lines.append(f"{pad}{kind} bone{sb.bone}")
        lines.append(f"{pad}{{")
        lines.append(f"{pad}\tOFFSET {offset[0]:.4f} {offset[1]:.4f} {offset[2]:.4f}")
        pos_ch = "Xposition Yposition Zposition " if depth == 0 else ""
        lines.append(f"{pad}\tCHANNELS {6 if depth == 0 else 3} {pos_ch}Zrotation Xrotation Yrotation")
        kids = by_parent.get(sb.bone, [])
        for child in kids:
            emit(child, child.offset, depth + 1)
        if not kids:
            end = offset if any(abs(c) > 1e-6 for c in offset) else (0.0, 100.0, 0.0)
            lines.append(f"{pad}\tEnd Site")
            lines.append(f"{pad}\t{{")
            lines.append(f"{pad}\t\tOFFSET {end[0]:.4f} {end[1]:.4f} {end[2]:.4f}")
            lines.append(f"{pad}\t}}")
        lines.append(f"{pad}}}")

    root = bones[0]
    emit(root, (0.0, 0.0, 0.0), 0)

    lines.append("MOTION")
    lines.append(f"Frames: {motion.frame_count}")
    lines.append(f"Frame Time: {frame_time:.6f}")
    previous: dict[int, tuple[int, int, int]] = {}
    for f in range(motion.frame_count):
        rx, ry, rz = motion.root_position(f)
        cells = [f"{rx:.4f}", f"{ry:.4f}", f"{rz:.4f}"]
        for bone in channel_order:
            raw = tuple(int(v) for v in motion.frames[f, bone])
            if f > 0:
                unwrapped = tuple(
                    last + ((r - last + 2048) % 4096 - 2048)
                    for r, last in zip(raw, previous[bone])
                )
            else:
                unwrapped = raw
            previous[bone] = unwrapped
            ax, ay, az = unwrapped
            cells.extend(f"{-a * 360.0 / 4096.0:.4f}" for a in (az, ax, ay))
        lines.append(" ".join(cells))
    return "\n".join(lines) + "\n"


def export_bvh(
    motion: MotionFile,
    bones: Sequence[SkeletonBone],
    out_path: str | Path,
    *,
    frame_time: float = DEFAULT_FRAME_TIME,
) -> Path:
    """Write a BioVision `.BVH` file to disk."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(export_bvh_text(motion, bones, frame_time=frame_time), encoding="ascii")
    return out


def parse_bvh_to_mc(text: str, *, source_name: str = "<bvh>") -> MotionFile:
    """Convert a BioVision `.BVH` with `bone<N>` joints back into an Outwars `MotionFile`."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines or lines[0].upper() != "HIERARCHY":
        raise ValueError("BVH text must start with HIERARCHY")

    joint_channels: list[tuple[int | None, list[str]]] = []
    current_bone: int | None = None
    in_end_site = False
    motion_idx = -1

    for idx, ln in enumerate(lines):
        upper = ln.upper()
        if upper == "MOTION":
            motion_idx = idx
            break
        parts = ln.split()
        head = parts[0].upper()
        if head in ("ROOT", "JOINT") and len(parts) >= 2:
            in_end_site = False
            jname = parts[1]
            if jname.lower().startswith("bone") and jname[4:].isdigit():
                current_bone = int(jname[4:])
            else:
                current_bone = None
        elif head == "END" and len(parts) >= 2 and parts[1].upper() == "SITE":
            in_end_site = True
        elif head == "CHANNELS" and not in_end_site:
            count = int(parts[1])
            ch_names = parts[2 : 2 + count]
            joint_channels.append((current_bone, ch_names))

    if motion_idx < 0:
        raise ValueError("BVH missing MOTION section")

    frame_count = 0
    data_start = motion_idx + 1
    for idx in range(motion_idx + 1, len(lines)):
        ln = lines[idx]
        low = ln.lower()
        if low.startswith("frames:"):
            frame_count = int(ln.split(":", 1)[1].strip())
        elif low.startswith("frame time:"):
            data_start = idx + 1
            break

    frame_lines = lines[data_start : data_start + frame_count]
    if len(frame_lines) < frame_count:
        raise ValueError(f"BVH declared {frame_count} frames, found {len(frame_lines)}")

    frames = np.zeros((frame_count, MC_VECTORS, 3), dtype="<i2")
    total_channels = sum(len(chs) for _, chs in joint_channels)

    def wrap_4096(deg_val: float) -> int:
        raw = int(round(-deg_val * 4096.0 / 360.0))
        return ((raw + 2048) % 4096) - 2048

    for f_idx, fline in enumerate(frame_lines):
        nums = [float(tok) for tok in fline.split()]
        if len(nums) < total_channels:
            raise ValueError(f"BVH frame {f_idx} has {len(nums)} values, expected {total_channels}")
        cursor = 0
        for bone, ch_names in joint_channels:
            pos = [0.0, 0.0, 0.0]
            rot = [0, 0, 0]
            has_pos = False
            for ch in ch_names:
                val = nums[cursor]
                cursor += 1
                cl = ch.lower()
                if cl == "xposition":
                    pos[0] = val
                    has_pos = True
                elif cl == "yposition":
                    pos[1] = val
                    has_pos = True
                elif cl == "zposition":
                    pos[2] = val
                    has_pos = True
                elif cl == "xrotation":
                    rot[0] = wrap_4096(val)
                elif cl == "yrotation":
                    rot[1] = wrap_4096(val)
                elif cl == "zrotation":
                    rot[2] = wrap_4096(val)
            if has_pos:
                rx = int(round(pos[0]))
                ry = int(round(pos[1] - ROOT_Y_OFFSET))
                if int(ry + ROOT_Y_OFFSET) < int(round(pos[1])):
                    ry += 1
                elif int(ry + ROOT_Y_OFFSET) > int(round(pos[1])):
                    ry -= 1
                rz = int(round(pos[2]))
                frames[f_idx, 0] = (
                    max(-32768, min(32767, rx)),
                    max(-32768, min(32767, ry)),
                    max(-32768, min(32767, rz)),
                )
            if bone is not None and 1 <= bone < MC_VECTORS:
                frames[f_idx, bone] = rot

    return MotionFile(frames=frames, source_name=source_name)
