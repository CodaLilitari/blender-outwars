# SPDX-License-Identifier: GPL-3.0-or-later
"""Outwars `.DPC` model, unit, structure, and level reader, writer, and OBJ exporter.

Follows `builder:0x409E30`, `dpc_fixup` (`0x4DD470` / `src/hook/dpc.c`),
`render_hierarchy` (`0x4DDB1C`), `render_mesh` (`0x4D4EA4`), and
`heightfield_point_test` (`0x50EE30`).
+Z is up in Outwars world space; marine bone skeletons sit below a bone-0 fixer node
that converts Y-up BioVision skeleton space into Outwars Z-up space.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import struct
import time
from typing import Any, Iterable

import numpy as np

from .tpc import TpcFile, write_png

DPC_MAGIC = b"DCPM"
DPC_VERSION = 0x43
DPC_DEFAULT_BASE = 0x80019C40
DPC_DEFAULT_SHIFT = 5

OP_MESH = 0
OP_GROUP = 1
OP_LOD = 2
OP_ANIMATION = 3
OP_TRANSLATION = 4
OP_TRANSFORM = 5
OP_LEAF6 = 6
OP_LEAF7 = 7
OP_LEAF8 = 8
OP_SWITCH = 9
OP_ZONE = 11
OP_SCALE = 12
OP_VOLUME = 13
OP_HEIGHTFIELD = 15

OPCODE_NAMES: dict[int, str] = {
    OP_MESH: "mesh",
    OP_GROUP: "group",
    OP_LOD: "lod",
    OP_ANIMATION: "animation",
    OP_TRANSLATION: "translation",
    OP_TRANSFORM: "transform",
    OP_LEAF6: "leaf6",
    OP_LEAF7: "leaf7",
    OP_LEAF8: "leaf8",
    OP_SWITCH: "switch",
    OP_ZONE: "zone",
    OP_SCALE: "scale",
    OP_VOLUME: "volume",
    OP_HEIGHTFIELD: "heightfield",
}

VALID_OPCODES = frozenset(OPCODE_NAMES.keys())

POLY_SPRITE = 0
POLY_BEAM = 1
POLY_TRIANGLE = 3
POLY_QUAD = 4

CMD_SEMI_TRANSPARENT = 0x02
CMD_TEXTURED = 0x04
CMD_QUAD = 0x08
CMD_SMOOTH = 0x10

# opcode -> (count_offset, count_size_bytes, first_ptr_offset, mode)
_LAYOUT: dict[int, tuple[int | None, int | None, int | None, str] | None] = {
    0: None,
    6: None,
    7: None,
    8: None,
    13: None,
    1: (0x14, 1, 0x18, "children"),
    2: (0x10, 4, 0x14, "records"),
    3: (0x0B, 1, 0x20, "children"),
    4: (0x12, 1, 0x14, "children"),
    5: (0x36, 1, 0x38, "children"),
    9: (0x06, 1, 0x10, "children"),
    11: (None, None, None, "pair"),
    12: (0x06, 2, 0x08, "children"),
    15: (0x0A, 1, 0x0C, "children"),
}

# Relocated auxiliary pointer field offset per opcode, matching `ow_dpc_fixup` (`src/hook/dpc.c`).
_AUX_PTR_OFFSET: dict[int, int] = {
    OP_ANIMATION: 0x1C,
    OP_LEAF7: 0x0C,
    OP_LEAF8: 0x0C,
    OP_SWITCH: 0x0C,
    OP_VOLUME: 0x08,
}

_HIDDEN_FLAG_OFFSET = {
    OP_GROUP: 0x15,
    OP_TRANSLATION: 0x13,
    OP_TRANSFORM: 0x37,
    OP_ZONE: 0x04,
}


@dataclass
class DpcPolygon:
    """Single polygon record inside a `.DPC` opcode-0 mesh."""

    poly_type: int                           # 3=tri, 4=quad, 0=sprite, 1=beam
    slots: tuple[int, int, int, int]         # vertex indices (CW about normal) or sprite params
    normal: tuple[int, int, int]             # 4.12 fixed-point face normal
    command: int = 0x20                      # PS1 GPU command byte (0x20..0x3E)
    colour: int = 0xFFFFFF                   # 0x00RRGGBB
    colour_words: int = 1                    # 1, or 3 for per-corner colour words
    extra_colours: tuple[int, ...] = ()      # optional 2 extra RGB words when colour_words == 3
    lighting: int = 0                        # +0x12 bits 3..5 (<2 face normal, >=2 corner normals)
    fog: int = 0                             # +0x14 bits 1..6 (63 = no fog)
    sort_bias: int = 0                       # +0x14 bits 7..12 signed (-32..31)
    packed14_extra: int = 0                  # +0x14 unread bits (bit 0 and bits 13..15) preserved verbatim
    uvs: list[tuple[int, int]] = field(default_factory=list)
    texture: int | None = None               # 9-bit .tpc texture index
    blend: int = 0                           # 0=half-and-half, 1=additive
    repeats: bool = False                    # +0x00 bit 7 (repeating texture window)
    repeat_window: int = 0xE2000000          # PlayStation 0xE2... texture-window word when repeats=True
    corner_normals: tuple[int, ...] | None = None  # indices into mesh.normals

    @property
    def is_textured(self) -> bool:
        return self.texture is not None and len(self.uvs) > 0

    @property
    def is_smooth(self) -> bool:
        return bool(self.command & CMD_SMOOTH)

    @property
    def is_semi_transparent(self) -> bool:
        return bool(self.command & CMD_SEMI_TRANSPARENT)

    @property
    def corner_count(self) -> int:
        if self.poly_type == POLY_TRIANGLE:
            return 3
        if self.poly_type == POLY_QUAD:
            return 4
        if self.poly_type in (POLY_SPRITE, POLY_BEAM):
            return 4
        return 0


@dataclass
class DpcMesh:
    """Opcode-0 mesh geometry (vertices, optional vertex normals, polygons, sphere)."""

    vertices: np.ndarray                     # int16 (V, 3) in mesh-local coordinates
    polygons: list[DpcPolygon]
    normals: np.ndarray | None = None        # int16 (N, 3) in 4.12 fixed point, if present
    sphere: tuple[int, int, int, int] = (0, 0, 0, 0)  # (cx, cy, cz, radius)
    special_id: int = 0
    raw_offset: int = 0
    vertex_base_offset: int = 0
    normal_base_offset: int | None = None
    header_flags: int = 0x10000              # +0x14 u32
    header_extra: int = 0                    # +0x18 u32 (non-zero on ~7.8k GOG meshes)

    def used_vertex_indices(self) -> set[int]:
        used: set[int] = set()
        for poly in self.polygons:
            if poly.poly_type == POLY_TRIANGLE:
                used.update(poly.slots[:3])
            elif poly.poly_type == POLY_QUAD:
                used.update(poly.slots[:4])
            elif poly.poly_type in (POLY_SPRITE, POLY_BEAM):
                used.add(poly.slots[0])
        return used

    def iter_faces_ccw(self):
        """Yield `(poly, corners_f64, uvs_or_none, normals_f64_or_none)` wound CCW."""
        verts = self.vertices.astype(np.float64)
        norms = self.normals.astype(np.float64) / 4096.0 if self.normals is not None else None
        for poly in self.polygons:
            s = poly.slots
            kind = poly.poly_type
            if kind == POLY_QUAD:
                order = (0, 3, 2, 1)
                corners = [tuple(float(c) for c in verts[s[i]]) for i in order]
            elif kind == POLY_TRIANGLE:
                order = (0, 2, 1)
                corners = [tuple(float(c) for c in verts[s[i]]) for i in order]
            elif kind in (POLY_SPRITE, POLY_BEAM):
                order = (3, 2, 1, 0)
                n = tuple(c / 4096.0 for c in poly.normal)
                right = (n[1], -n[0], 0.0) if abs(n[2]) < 0.99 else (1.0, 0.0, 0.0)
                mag = math.sqrt(right[0] ** 2 + right[1] ** 2 + right[2] ** 2) or 1.0
                right = (right[0] / mag, right[1] / mag, right[2] / mag)
                if kind == POLY_SPRITE:
                    up = (
                        n[1] * right[2] - n[2] * right[1],
                        n[2] * right[0] - n[0] * right[2],
                        n[0] * right[1] - n[1] * right[0],
                    )
                    w, h = float(s[1]), float(s[2])
                else:
                    up = (0.0, 0.0, 1.0)
                    w = float(s[1] - 0x10000 if s[1] >= 0x8000 else s[1])
                    h = float(s[2] - 0x10000 if s[2] >= 0x8000 else s[2])
                center = verts[s[0]]
                corners = [
                    (
                        float(center[0]) + a * w * right[0] + e * h * up[0],
                        float(center[1]) + a * w * right[1] + e * h * up[1],
                        float(center[2]) + a * w * right[2] + e * h * up[2],
                    )
                    for a, e in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
                ]
            else:
                continue

            uvs = [poly.uvs[i] for i in order] if len(poly.uvs) > max(order) else None
            cn = poly.corner_normals
            face_normals = None
            if cn is not None and norms is not None and len(cn) > max(order):
                if max(cn[i] for i in order) < len(norms):
                    face_normals = [tuple(float(c) for c in norms[cn[i]]) for i in order]
            yield poly, corners, uvs, face_normals


@dataclass
class DpcLodBand:
    near: int
    far: int
    child_id: int


@dataclass
class DpcHeightfield:
    """Opcode-15 collision heightfield grid."""

    extent: tuple[int, int]
    origin: tuple[int, int, int]
    cell_shift: tuple[int, int]
    sub_shift: tuple[int, int]
    cells_x: int
    cells_y: int
    two_layers: bool
    cells: np.ndarray  # int16 (cells_y * cells_x, 1|2, 10)
    header_size_field: int = 0
    raw_offset: int = 0
    node_offset: int = 0


@dataclass
class DpcNode:
    """Node in the `.DPC` scene graph (DAG addressed by `node_id`)."""

    node_id: int
    opcode: int
    special_id: int = 0
    children: list[int] = field(default_factory=list)
    flags: int = 0
    sphere: tuple[int, int, int, int] = (0, 0, 0, 0)         # opcode 1
    lod_center: tuple[int, int, int] = (0, 0, 0)             # opcode 2
    lod_bands: list[DpcLodBand] = field(default_factory=list)
    anim_type: int = 0                                        # opcode 3 (+0x0A)
    anim_frame: int = 0                                       # opcode 3 (+0x0C)
    anim_raw_header: bytes = b""                              # opcode 3 (+0x04..+0x1F, 28 bytes)
    translation: tuple[int, int, int] = (0, 0, 0)            # opcodes 4, 5
    rotation_fixed: tuple[int, ...] = (                       # opcode 5: 9 x i32 (4.12, col-major)
        4096, 0, 0,
        0, 4096, 0,
        0, 0, 4096,
    )
    bone: int = 0                                             # opcode 5 (+0x34)
    switch_instance: int = 0                                  # opcode 9 (+0x04)
    switch_state: int = 0                                     # opcode 9 (+0x07)
    switch_extra: int = 0                                     # opcode 9 (+0x08 u32)
    aux_node_id: int | None = None                            # relocated node ptr on op 3(+1C), 7/8(+0C), 9(+0C), 13(+08)
    scale_shift: int = DPC_DEFAULT_SHIFT                      # opcode 12 (+0x04)
    mesh: DpcMesh | None = None                               # opcode 0
    heightfield: DpcHeightfield | None = None                 # opcode 15
    zone_volumes: list[bytes] = field(default_factory=list)   # opcode 11 raw convex volume records
    raw_payload: bytes = b""                                  # opcodes 6, 7, 8 (0x40/0x70), 13 (0x7C) raw body
    raw_offset: int = 0

    @property
    def is_hidden(self) -> bool:
        return self.opcode in _HIDDEN_FLAG_OFFSET and bool(self.flags & 2)

    def rotation_matrix(self) -> np.ndarray:
        """Return 3x3 float64 rotation matrix (applied as `R @ v`, matching `dpc_tool`)."""
        m = np.array(self.rotation_fixed, dtype=np.float64) / 4096.0
        # Stored by columns in the file: entry (row=i, col=j) is m[j*3 + i].
        return m.reshape((3, 3)).T


@dataclass
class EvaluatedInstance:
    """Mesh instance evaluated to root-space AND bone-local space."""

    node_id: int
    mesh: DpcMesh
    rotation: np.ndarray                      # float64 (3, 3) world rotation
    translation: np.ndarray                   # float64 (3,) world translation
    scale: float                              # world scale
    shift: int
    bone_ancestors: tuple[int, ...] = ()
    bone_local_rotation: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    bone_local_translation: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    bone_local_scale: float = 1.0


@dataclass
class DpcFile:
    """Decoded `.DPC` model/level database."""

    roots: list[int]
    nodes: dict[int, DpcNode]
    root_shift: int = DPC_DEFAULT_SHIFT
    timestamp: int = 0
    base: int = DPC_DEFAULT_BASE
    version: int = DPC_VERSION
    raw_size: int = 0

    @classmethod
    def from_bytes(cls, data: bytes) -> "DpcFile":
        return parse_dpc(data)

    @classmethod
    def from_file(cls, path: str | Path) -> "DpcFile":
        return parse_dpc(Path(path).read_bytes())

    def to_bytes(self) -> bytes:
        return write_dpc(self)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.to_bytes())
        return out

    @property
    def special_id(self) -> int:
        if not self.roots:
            return 0
        return self.nodes[self.roots[0]].special_id

    def nodes_by_opcode(self, opcode: int) -> list[DpcNode]:
        return [n for n in self.nodes.values() if n.opcode == opcode]

    def meshes(self) -> list[DpcNode]:
        return self.nodes_by_opcode(OP_MESH)

    def heightfields(self) -> list[DpcHeightfield]:
        return [
            n.heightfield
            for n in self.nodes.values()
            if n.opcode == OP_HEIGHTFIELD and n.heightfield is not None
        ]

    def ids_by_opcode(self, opcode: int) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        for nid, node in self.nodes.items():
            if node.opcode == opcode:
                out.setdefault(node.special_id, []).append(nid)
        return out

    def bone_nodes(self) -> dict[int, DpcNode]:
        """Map non-zero bone channel -> transform node."""
        return {
            n.bone: n
            for n in self.nodes.values()
            if n.opcode == OP_TRANSFORM and n.bone > 0
        }

    def node_shifts(self) -> dict[int, int]:
        shifts: dict[int, int] = {}
        stack = [(rid, self.root_shift) for rid in reversed(self.roots)]
        while stack:
            nid, sh = stack.pop()
            if nid in shifts:
                continue
            shifts[nid] = sh
            node = self.nodes[nid]
            child_sh = node.scale_shift if node.opcode == OP_SCALE else sh
            for cid in reversed(node.children):
                stack.append((cid, child_sh))
        return shifts


def angles_to_matrix_fixed_rows(ax: float, ay: float, az: float) -> tuple[float, ...]:
    """Outwars `angles_to_matrix` (`0x4C5DB0`): angles in 4096ths of a turn.

    Returned by rows as `Ry(y) * Rx(x) * Rz(z)`, matching opcode-5's stored buffer.
    The renderer transposes this column-major buffer, applying `Rz(-z) * Rx(-x) * Ry(-y)`.
    """
    turn = 2.0 * math.pi / 4096.0
    sx, cx = math.sin(ax * turn), math.cos(ax * turn)
    sy, cy = math.sin(ay * turn), math.cos(ay * turn)
    sz, cz = math.sin(az * turn), math.cos(az * turn)
    return (
        cy * cz + sy * sx * sz,
        sy * sx * cz - cy * sz,
        sy * cx,
        cx * sz,
        cx * cz,
        -sx,
        cy * sx * sz - sy * cz,
        cy * sx * cz + sy * sz,
        cy * cx,
    )


def angles_to_rotation_matrix(ax: float, ay: float, az: float) -> np.ndarray:
    """Return 3x3 float64 rotation matrix applied to vectors by `render_hierarchy`."""
    m = angles_to_matrix_fixed_rows(ax, ay, az)
    return np.array(m, dtype=np.float64).reshape((3, 3)).T


def rotation_matrix_to_fixed_columns(rot: np.ndarray) -> tuple[int, ...]:
    """Convert 3x3 rotation matrix `R` (applied as `R @ v`) to opcode-5's 9 i32 4.12 tuple."""
    arr = np.asarray(rot, dtype=np.float64)
    if arr.shape != (3, 3):
        raise ValueError(f"Expected 3x3 matrix, got {arr.shape}")
    cols = arr.T.reshape(9)
    return tuple(int(round(v * 4096.0)) for v in cols)


def compute_bounding_sphere(vertices: np.ndarray) -> tuple[int, int, int, int]:
    """Compute an integer bounding sphere `(cx, cy, cz, radius)` containing all vertices."""
    arr = np.asarray(vertices, dtype=np.float64)
    if arr.size == 0:
        return (0, 0, 0, 0)
    pts = arr.reshape((-1, 3))
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    center = 0.5 * (lo + hi)
    radius = float(np.max(np.linalg.norm(pts - center, axis=1)))
    return (
        int(round(center[0])),
        int(round(center[1])),
        int(round(center[2])),
        int(math.ceil(radius)),
    )


def parse_dpc(data: bytes) -> DpcFile:
    """Parse a binary `.DPC` file into a structured `DpcFile`."""
    if len(data) < 0x18 or data[:4] != DPC_MAGIC:
        raise ValueError("Not a .dpc file (missing DCPM magic)")
    version, timestamp, base, root_shift, roots_ptr = struct.unpack_from("<5I", data, 4)
    if version != DPC_VERSION:
        raise ValueError(f"Unsupported .dpc version {version:#x} (expected {DPC_VERSION:#x})")

    def u32(off: int) -> int:
        return struct.unpack_from("<I", data, off)[0]

    def at(ptr: int) -> int:
        off = (ptr - base) & ~3
        if not (0 <= off < len(data)):
            raise ValueError(
                f"Pointer {ptr:#x} resolves outside file (offset {off:#x}, size {len(data):#x})"
            )
        return off

    roots_off = at(roots_ptr)
    root_count = u32(roots_off)
    if roots_off + 4 + 4 * root_count > len(data):
        raise ValueError(f"Root pointer list of {root_count} exceeds file size")
    root_offsets = [at(p) for p in struct.unpack_from(f"<{root_count}I", data, roots_off + 4)]

    # First pass: discover reachable node offsets and per-node shift.
    offset_to_id: dict[int, int] = {}
    node_shifts_by_off: dict[int, int] = {}
    stack: list[tuple[int, int]] = [(ro, root_shift) for ro in reversed(root_offsets)]
    raw_children_map: dict[int, list[int]] = {}
    raw_lod_map: dict[int, list[tuple[int, int, int]]] = {}
    raw_aux_ptr_map: dict[int, int] = {}

    while stack:
        o, sh = stack.pop()
        if o in offset_to_id:
            continue
        op = data[o]
        if op not in _LAYOUT:
            raise ValueError(f"Bad hierarchy opcode {op} at {o:#x}")
        offset_to_id[o] = -1
        node_shifts_by_off[o] = sh

        # Capture relocated auxiliary pointer (matching `ow_dpc_fixup` in `src/hook/dpc.c`).
        aux_off = _AUX_PTR_OFFSET.get(op)
        if aux_off is not None and o + aux_off + 4 <= len(data):
            raw_aux = u32(o + aux_off)
            if raw_aux != 0:
                raw_aux_ptr_map[o] = at(raw_aux)

        lay = _LAYOUT[op]
        kids: list[int] = []
        if lay is not None:
            count_at, size, first, how = lay
            if how == "pair":
                kids = [at(u32(o + 8)), at(u32(o + 0xC))]
            else:
                assert count_at is not None and size is not None and first is not None
                fmt = {1: "<B", 2: "<H", 4: "<I"}[size]
                cnt = struct.unpack_from(fmt, data, o + count_at)[0]
                ptrs = struct.unpack_from(f"<{cnt}I", data, o + first)
                if how == "records":
                    bands: list[tuple[int, int, int]] = []
                    for p in ptrs:
                        rec = at(p)
                        far, near = struct.unpack_from("<II", data, rec)
                        c_off = at(u32(rec + 8))
                        bands.append((near, far, c_off))
                        kids.append(c_off)
                    raw_lod_map[o] = bands
                else:
                    kids = [at(p) for p in ptrs]
        raw_children_map[o] = kids
        next_sh = struct.unpack_from("<H", data, o + 4)[0] if op == OP_SCALE else sh
        for c_off in reversed(kids):
            stack.append((c_off, next_sh))

    sorted_offsets = sorted(offset_to_id.keys())
    for idx, o in enumerate(sorted_offsets):
        offset_to_id[o] = idx

    nodes: dict[int, DpcNode] = {}
    for o in sorted_offsets:
        nid = offset_to_id[o]
        op = data[o]
        sid = struct.unpack_from("<H", data, o + 2)[0]
        child_ids = [offset_to_id[c] for c in raw_children_map[o]]
        aux_nid: int | None = None
        if o in raw_aux_ptr_map:
            aux_target = raw_aux_ptr_map[o]
            if aux_target in offset_to_id:
                aux_nid = offset_to_id[aux_target]

        node = DpcNode(
            node_id=nid,
            opcode=op,
            special_id=sid,
            children=child_ids,
            aux_node_id=aux_nid,
            raw_offset=o,
        )
        if op in _HIDDEN_FLAG_OFFSET:
            node.flags = data[o + _HIDDEN_FLAG_OFFSET[op]]

        if op == OP_MESH:
            node.mesh = _parse_mesh(data, o, base, at, u32)
        elif op == OP_GROUP:
            node.sphere = struct.unpack_from("<4i", data, o + 4)
        elif op == OP_LOD:
            node.lod_center = struct.unpack_from("<3i", data, o + 4)
            node.lod_bands = [
                DpcLodBand(near=near, far=far, child_id=offset_to_id[c_off])
                for near, far, c_off in raw_lod_map[o]
            ]
        elif op == OP_ANIMATION:
            node.anim_type = data[o + 0x0A]
            node.anim_frame = data[o + 0x0C]
            node.anim_raw_header = data[o + 4 : min(o + 0x20, len(data))]
        elif op == OP_TRANSLATION:
            node.translation = struct.unpack_from("<3i", data, o + 4)
        elif op == OP_TRANSFORM:
            node.rotation_fixed = struct.unpack_from("<9i", data, o + 4)
            node.translation = struct.unpack_from("<3i", data, o + 0x28)
            node.bone = struct.unpack_from("<H", data, o + 0x34)[0]
        elif op == OP_SWITCH:
            node.switch_instance = struct.unpack_from("<H", data, o + 4)[0]
            node.switch_state = data[o + 7]
            node.switch_extra = u32(o + 8)
        elif op == OP_ZONE:
            vol_count = data[o + 6]
            vol_ptrs = struct.unpack_from(f"<{vol_count}I", data, o + 0x10)
            for vp in vol_ptrs:
                vo = at(vp)
                planes = data[vo]
                v_size = 0x64 if planes > 3 else 0x34
                node.zone_volumes.append(data[vo : min(vo + v_size, len(data))])
        elif op == OP_SCALE:
            node.scale_shift = struct.unpack_from("<H", data, o + 4)[0]
        elif op == OP_VOLUME:
            # All GOG opcode-13 volumes are 0x7C bytes (0x1C header + 6*16 plane records).
            node.raw_payload = data[o : min(o + 0x7C, len(data))]
        elif op == OP_LEAF8:
            # Opcode-8 collision nodes are 0x70 bytes when plane count at +4 > 3, else 0x40 bytes.
            planes = data[o + 4] if o + 4 < len(data) else 0
            leaf8_size = 0x70 if planes > 3 else 0x40
            node.raw_payload = data[o : min(o + leaf8_size, len(data))]
        elif op in (OP_LEAF6, OP_LEAF7):
            node.raw_payload = data[o : min(o + 0x10, len(data))]
        elif op == OP_HEIGHTFIELD:
            node.heightfield = _parse_heightfield(data, o, node_shifts_by_off[o], at, u32)

        nodes[nid] = node

    roots = [offset_to_id[ro] for ro in root_offsets]
    return DpcFile(
        roots=roots,
        nodes=nodes,
        root_shift=root_shift,
        timestamp=timestamp,
        base=base,
        version=version,
        raw_size=len(data),
    )


def _parse_mesh(data: bytes, o: int, base: int, at, u32) -> DpcMesh:
    sid = struct.unpack_from("<H", data, o + 2)[0]
    v_off = at(u32(o + 4))
    raw_n_ptr = u32(o + 8)
    n_off_cand = (raw_n_ptr - base) & ~3
    n_off = n_off_cand if 0 <= n_off_cand < len(data) else None
    p_off = at(u32(o + 0xC))
    poly_count = u32(o + 0x10)
    header_flags = u32(o + 0x14)
    header_extra = u32(o + 0x18)
    sphere = struct.unpack_from("<4i", data, o + 0x1C)

    polygons: list[DpcPolygon] = []
    max_v = -1
    max_n = -1
    p = p_off
    for _ in range(poly_count):
        length = data[p + 2]
        if length == 0 or p + length * 4 > len(data):
            raise ValueError(f"Invalid polygon length {length} at {p:#x}")
        uv_count = data[p] & 0x7F
        repeats = bool(data[p] & 0x80)
        color_count = data[p + 1]
        slots = struct.unpack_from("<4H", data, p + 4)
        normal = struct.unpack_from("<3h", data, p + 0xC)
        flags12 = data[p + 0x12]
        kind = flags12 & 7
        lighting = (flags12 >> 3) & 7
        offsets13 = data[p + 0x13]
        packed14 = struct.unpack_from("<I", data, p + 0x14)[0]
        fog = (packed14 & 0x7F) >> 1
        shifted = (packed14 << 19) & 0xFFFFFFFF
        sort_bias = ((shifted - (1 << 32)) if (shifted & 0x80000000) else shifted) >> 26
        packed14_extra = packed14 & 0xE001

        col_word0 = struct.unpack_from("<I", data, p + 0x18)[0]
        command = (col_word0 >> 24) & 0xFF
        colour = col_word0 & 0xFFFFFF
        extra_colours: tuple[int, ...] = ()
        if color_count > 1:
            extra_colours = tuple(
                struct.unpack_from("<I", data, p + 0x18 + 4 * c)[0] & 0xFFFFFF
                for c in range(1, color_count)
            )

        uvs: list[tuple[int, int]] = []
        texture: int | None = None
        blend = 0
        repeat_window = 0xE2000000
        if uv_count:
            uv_at = p + 0x18 + 4 * ((offsets13 >> 4) & 7)
            uvs = [struct.unpack_from("<2H", data, uv_at + 4 * i) for i in range(uv_count)]
            tex_word = struct.unpack_from("<H", data, uv_at + 4 * uv_count)[0]
            texture = tex_word & 0x1FF
            blend = (tex_word >> 12) & 3
            if repeats and (uv_at + 4 * uv_count + 8 <= p + length * 4):
                repeat_window = struct.unpack_from("<I", data, uv_at + 4 * uv_count + 4)[0]

        corner_normals: tuple[int, ...] | None = None
        if (command & CMD_SMOOTH) and color_count == 1 and n_off is not None:
            n_at = p + 0x18 + 4 * (offsets13 & 0xF)
            n_cnt = 4 if (command & CMD_QUAD) else 3
            if n_at + 2 * n_cnt <= p + length * 4:
                corner_normals = struct.unpack_from(f"<{n_cnt}H", data, n_at)
                if corner_normals:
                    max_n = max(max_n, max(corner_normals))

        if kind == POLY_TRIANGLE:
            max_v = max(max_v, slots[0], slots[1], slots[2])
        elif kind == POLY_QUAD:
            max_v = max(max_v, slots[0], slots[1], slots[2], slots[3])
        elif kind in (POLY_SPRITE, POLY_BEAM):
            max_v = max(max_v, slots[0])

        polygons.append(
            DpcPolygon(
                poly_type=kind,
                slots=slots,
                normal=normal,
                command=command,
                colour=colour,
                colour_words=color_count,
                extra_colours=extra_colours,
                lighting=lighting,
                fog=fog,
                sort_bias=sort_bias,
                packed14_extra=packed14_extra,
                uvs=uvs,
                texture=texture,
                blend=blend,
                repeats=repeats,
                repeat_window=repeat_window,
                corner_normals=corner_normals,
            )
        )
        p += length * 4

    if max_v >= 0:
        v_count = max_v + 1
        if v_off + v_count * 8 > len(data):
            raise ValueError(f"Mesh at {o:#x} references vertex {max_v} past EOF")
        raw_v = np.frombuffer(data, dtype="<i2", count=v_count * 4, offset=v_off).reshape((v_count, 4))
        vertices = raw_v[:, :3].copy()
    else:
        vertices = np.zeros((0, 3), dtype="<i2")

    normals_arr: np.ndarray | None = None
    if n_off is not None and max_n >= 0:
        n_count = max_n + 1
        if n_off + n_count * 8 <= len(data):
            raw_n = np.frombuffer(data, dtype="<i2", count=n_count * 4, offset=n_off).reshape((n_count, 4))
            normals_arr = raw_n[:, :3].copy()

    return DpcMesh(
        vertices=vertices,
        polygons=polygons,
        normals=normals_arr,
        sphere=sphere,
        special_id=sid,
        raw_offset=o,
        vertex_base_offset=v_off,
        normal_base_offset=n_off,
        header_flags=header_flags,
        header_extra=header_extra,
    )


def _parse_heightfield(data: bytes, node_off: int, node_shift: int, at, u32) -> DpcHeightfield:
    t = at(u32(node_off + 4))
    total, w, h, ox, oy, oz = struct.unpack_from("<6i", data, t)
    sx, subx, sy, suby = data[t + 0x18 : t + 0x1C]
    two = bool(data[t + 0x1C] & 1)
    cx = w >> (sx + node_shift)
    cy = h >> (sy + node_shift)
    expected_total = 0x20 + (cx + 1) * (cy + 1) * 20
    if total != expected_total:
        raise ValueError(
            f"Heightfield at {node_off:#x}: header size {total} != {expected_total}"
        )
    layers = 2 if two else 1
    cell_bytes = cx * cy * layers * 20
    if t + 0x20 + cell_bytes > len(data):
        raise ValueError(f"Heightfield at {node_off:#x} cells exceed file size")
    cells = np.frombuffer(
        data, dtype="<i2", count=cx * cy * layers * 10, offset=t + 0x20
    ).reshape((cx * cy, layers, 10)).copy()
    return DpcHeightfield(
        extent=(w, h),
        origin=(ox, oy, oz),
        cell_shift=(sx, sy),
        sub_shift=(subx, suby),
        cells_x=cx,
        cells_y=cy,
        two_layers=two,
        cells=cells,
        header_size_field=total,
        raw_offset=t,
        node_offset=node_off,
    )


def _encode_polygon(poly: DpcPolygon) -> bytes:
    """Serialize one `DpcPolygon` into 32-bit aligned `.DPC` polygon bytes."""
    uv_count = len(poly.uvs) if poly.texture is not None else 0
    if uv_count > 127:
        raise ValueError(f"Polygon UV count {uv_count} exceeds 127")
    color_count = max(1, poly.colour_words)

    words: list[int] = []
    cmd = poly.command & 0xFF
    if uv_count > 0:
        cmd |= CMD_TEXTURED
    if poly.poly_type == POLY_QUAD:
        cmd |= CMD_QUAD
    words.append((cmd << 24) | (poly.colour & 0xFFFFFF))
    for i in range(1, color_count):
        cval = poly.extra_colours[i - 1] if i - 1 < len(poly.extra_colours) else poly.colour
        words.append((cmd << 24) | (cval & 0xFFFFFF))

    uv_word_off = 0
    if uv_count > 0:
        uv_word_off = len(words)
        for u, v in poly.uvs:
            words.append((int(u) & 0xFFFF) | ((int(v) & 0xFFFF) << 16))
        tex_word = 0x4000 | (int(poly.texture or 0) & 0x1FF) | ((int(poly.blend) & 3) << 12)
        words.append(tex_word)
        if poly.repeats:
            words.append(int(poly.repeat_window) & 0xFFFFFFFF)

    normal_word_off = len(words)
    if (cmd & CMD_SMOOTH) and color_count == 1 and poly.corner_normals:
        cn = list(poly.corner_normals)
        n_expected = 4 if (cmd & CMD_QUAD) else 3
        while len(cn) < n_expected:
            cn.append(cn[-1])
        packed_n = struct.pack(f"<{n_expected}H", *(int(x) & 0xFFFF for x in cn[:n_expected]))
        if len(packed_n) % 4:
            packed_n += b"\x00\x00"
        words.extend(struct.unpack(f"<{len(packed_n) // 4}I", packed_n))

    total_words = 6 + len(words)
    if total_words > 255:
        raise ValueError(f"Polygon length {total_words} words exceeds u8 max 255")

    is_quad = poly.poly_type == POLY_QUAD
    is_smooth = bool(cmd & CMD_SMOOTH)
    if uv_count > 0:
        gpu_pkt = (12 if is_quad else 10) if is_smooth else (9 if is_quad else 7)
    else:
        gpu_pkt = (8 if is_quad else 6) if is_smooth else (5 if is_quad else 4)

    b0 = (uv_count & 0x7F) | (0x80 if (poly.repeats and uv_count > 0) else 0)
    # Upper 2 bits of +0x12 across all 96 GOG DPCs: 1 + textured + smooth (0x40/0x80/0xC0).
    hi_bits = (1 + (1 if uv_count > 0 else 0) + (1 if is_smooth else 0)) << 6
    b12 = (poly.poly_type & 7) | ((poly.lighting & 7) << 3) | hi_bits
    b13 = ((uv_word_off & 7) << 4) | (normal_word_off & 0xF)
    packed14 = (
        ((poly.fog & 0x3F) << 1)
        | ((poly.sort_bias & 0x3F) << 7)
        | (poly.packed14_extra & 0xE001)
    )

    header = struct.pack(
        "<BBBB4H3hBBHH",
        b0,
        color_count & 0xFF,
        total_words & 0xFF,
        gpu_pkt & 0xFF,
        *(int(x) & 0xFFFF for x in poly.slots),
        *(int(max(-32768, min(32767, n))) for n in poly.normal),
        b12,
        b13,
        packed14 & 0xFFFF,
        0,
    )
    tail = struct.pack(f"<{len(words)}I", *words)
    return header + tail


def write_dpc(dpc: DpcFile) -> bytes:
    """Serialize a `DpcFile` into a valid, pointer-relocated binary `.DPC` buffer.

    Every pointer touched by `ow_dpc_fixup` (`src/hook/dpc.c`) — including mesh
    buffers, child lists, LOD records, zone volumes, heightfield grids, and
    auxiliary node pointers on opcodes 3 (`+0x1C`), 7/8 (`+0x0C`), 9 (`+0x0C`),
    and 13 (`+0x08`) — is relocated cleanly relative to `dpc.base`.
    """
    base = dpc.base or DPC_DEFAULT_BASE
    timestamp = dpc.timestamp or int(time.time())

    buf = bytearray()

    def align4() -> None:
        pad = (-len(buf)) & 3
        if pad:
            buf.extend(b"\x00" * pad)

    def alloc(payload: bytes) -> int:
        align4()
        off = len(buf)
        buf.extend(payload)
        align4()
        return base + off

    # Reserve 0x18-byte file header
    buf.extend(b"\x00" * 0x18)

    mesh_ptrs: dict[int, tuple[int, int, int, int]] = {}
    hf_ptrs: dict[int, int] = {}
    zone_vol_ptrs: dict[int, list[int]] = {}
    node_order = sorted(dpc.nodes.keys())

    for nid in node_order:
        node = dpc.nodes[nid]
        if node.opcode == OP_MESH:
            if node.mesh is None:
                raise ValueError(f"Mesh node {nid} has mesh=None")
            mesh = node.mesh
            v_arr = np.asarray(mesh.vertices, dtype="<i2")
            if v_arr.ndim != 2 or v_arr.shape[1] != 3:
                raise ValueError(f"Mesh {nid} vertices must have shape (V, 3), got {v_arr.shape}")
            v_padded = np.zeros((len(v_arr), 4), dtype="<i2")
            if len(v_arr):
                v_padded[:, :3] = v_arr
            v_ptr = alloc(v_padded.tobytes() if len(v_arr) else b"\x00" * 8)

            if mesh.normals is not None and len(mesh.normals) > 0:
                n_arr = np.asarray(mesh.normals, dtype="<i2")
                n_padded = np.zeros((len(n_arr), 4), dtype="<i2")
                n_padded[:, :3] = n_arr
                n_ptr = alloc(n_padded.tobytes())
            else:
                n_ptr = 0xFFFFFFFF

            poly_blob = b"".join(_encode_polygon(poly) for poly in mesh.polygons)
            p_ptr = alloc(poly_blob if poly_blob else b"\x00" * 4)
            mesh_ptrs[nid] = (v_ptr, n_ptr, p_ptr, len(mesh.polygons))

        elif node.opcode == OP_HEIGHTFIELD and node.heightfield is not None:
            hf = node.heightfield
            total = 0x20 + (hf.cells_x + 1) * (hf.cells_y + 1) * 20
            hdr = struct.pack(
                "<6i8B",
                total,
                hf.extent[0],
                hf.extent[1],
                hf.origin[0],
                hf.origin[1],
                hf.origin[2],
                hf.cell_shift[0],
                hf.sub_shift[0],
                hf.cell_shift[1],
                hf.sub_shift[1],
                1 if hf.two_layers else 0,
                0,
                0,
                0,
            )
            cells_bytes = np.ascontiguousarray(hf.cells, dtype="<i2").tobytes()
            hf_ptrs[nid] = alloc(hdr + cells_bytes)

        elif node.opcode == OP_ZONE:
            zone_vol_ptrs[nid] = [alloc(vol if vol else b"\x00" * 0x34) for vol in node.zone_volumes]

    # Allocate space for every node (and LOD band records) so arbitrary DAG references resolve.
    node_offsets: dict[int, int] = {}
    lod_record_offsets: dict[int, list[int]] = {}

    for nid in node_order:
        node = dpc.nodes[nid]
        align4()
        node_offsets[nid] = len(buf)
        op = node.opcode
        if op == OP_MESH:
            size = 0x2C
        elif op == OP_GROUP:
            size = 0x18 + 4 * len(node.children)
        elif op == OP_LOD:
            size = 0x14 + 4 * len(node.lod_bands)
        elif op == OP_ANIMATION:
            size = 0x20 + 4 * len(node.children)
        elif op == OP_TRANSLATION:
            size = 0x14 + 4 * len(node.children)
        elif op == OP_TRANSFORM:
            size = 0x38 + 4 * len(node.children)
        elif op == OP_SWITCH:
            size = 0x10 + 4 * len(node.children)
        elif op == OP_ZONE:
            size = 0x10 + 4 * len(zone_vol_ptrs.get(nid, []))
        elif op == OP_SCALE:
            size = 0x08 + 4 * len(node.children)
        elif op == OP_HEIGHTFIELD:
            size = 0x0C + 4 * len(node.children)
        elif op == OP_VOLUME:
            size = max(0x7C, len(node.raw_payload))
            size = (size + 3) & ~3
        elif op == OP_LEAF8:
            planes = node.raw_payload[4] if len(node.raw_payload) > 4 else 0
            min_sz = 0x70 if planes > 3 else 0x40
            size = max(min_sz, len(node.raw_payload))
            size = (size + 3) & ~3
        elif op in (OP_LEAF6, OP_LEAF7):
            size = max(16, len(node.raw_payload))
            size = (size + 3) & ~3
        else:
            raise ValueError(f"Unsupported opcode {op} on node {nid}")
        buf.extend(b"\x00" * size)

        if op == OP_LOD:
            recs: list[int] = []
            for _ in node.lod_bands:
                align4()
                recs.append(len(buf))
                buf.extend(b"\x00" * 12)
            lod_record_offsets[nid] = recs

    def ptr_of(nid: int) -> int:
        if nid not in node_offsets:
            raise ValueError(f"Referenced node id {nid} does not exist in DpcFile")
        return base + node_offsets[nid]

    # Populate each node in place.
    for nid in node_order:
        node = dpc.nodes[nid]
        o = node_offsets[nid]
        op = node.opcode
        sid = node.special_id & 0xFFFF

        if op == OP_MESH:
            mesh = node.mesh
            assert mesh is not None
            v_ptr, n_ptr, p_ptr, p_cnt = mesh_ptrs[nid]
            struct.pack_into(
                "<BBHIIIIII4i",
                buf,
                o,
                OP_MESH,
                0xFF,
                sid,
                v_ptr,
                n_ptr,
                p_ptr,
                p_cnt,
                mesh.header_flags,
                mesh.header_extra,
                *mesh.sphere,
            )
        elif op == OP_GROUP:
            if len(node.children) > 255:
                raise ValueError(f"Group node {nid} has {len(node.children)} children (max 255)")
            struct.pack_into(
                "<BBH4iBBH",
                buf,
                o,
                OP_GROUP,
                0x07,
                sid,
                *node.sphere,
                len(node.children),
                node.flags & 0xFF,
                0,
            )
            for i, cid in enumerate(node.children):
                struct.pack_into("<I", buf, o + 0x18 + 4 * i, ptr_of(cid))
        elif op == OP_LOD:
            struct.pack_into(
                "<BBH3iI",
                buf,
                o,
                OP_LOD,
                0x06,
                sid,
                *node.lod_center,
                len(node.lod_bands),
            )
            for i, (band, rec_off) in enumerate(zip(node.lod_bands, lod_record_offsets[nid])):
                struct.pack_into("<I", buf, o + 0x14 + 4 * i, base + rec_off)
                struct.pack_into("<III", buf, rec_off, band.far, band.near, ptr_of(band.child_id))
        elif op == OP_ANIMATION:
            if len(node.children) > 255:
                raise ValueError(f"Animation node {nid} has {len(node.children)} children (max 255)")
            struct.pack_into("<BBH", buf, o, OP_ANIMATION, 0x09, sid)
            if node.anim_raw_header:
                hdr_slice = node.anim_raw_header[:28]
                buf[o + 4 : o + 4 + len(hdr_slice)] = hdr_slice
            buf[o + 0x0A] = node.anim_type & 0xFF
            buf[o + 0x0B] = len(node.children)
            buf[o + 0x0C] = node.anim_frame & 0xFF
            aux_val = ptr_of(node.aux_node_id) if node.aux_node_id is not None else 0
            struct.pack_into("<I", buf, o + 0x1C, aux_val)
            for i, cid in enumerate(node.children):
                struct.pack_into("<I", buf, o + 0x20 + 4 * i, ptr_of(cid))
        elif op == OP_TRANSLATION:
            if len(node.children) > 255:
                raise ValueError(f"Translation node {nid} has {len(node.children)} children (max 255)")
            struct.pack_into(
                "<BBH3iHBB",
                buf,
                o,
                OP_TRANSLATION,
                0x0B,
                sid,
                *node.translation,
                0,
                len(node.children),
                node.flags & 0xFF,
            )
            for i, cid in enumerate(node.children):
                struct.pack_into("<I", buf, o + 0x14 + 4 * i, ptr_of(cid))
        elif op == OP_TRANSFORM:
            if len(node.children) > 255:
                raise ValueError(f"Transform node {nid} has {len(node.children)} children (max 255)")
            struct.pack_into(
                "<BBH9i3iHBB",
                buf,
                o,
                OP_TRANSFORM,
                0x0B,
                sid,
                *node.rotation_fixed,
                *node.translation,
                node.bone & 0xFFFF,
                len(node.children),
                node.flags & 0xFF,
            )
            for i, cid in enumerate(node.children):
                struct.pack_into("<I", buf, o + 0x38 + 4 * i, ptr_of(cid))
        elif op == OP_SWITCH:
            if len(node.children) > 255:
                raise ValueError(f"Switch node {nid} has {len(node.children)} children (max 255)")
            aux_val = ptr_of(node.aux_node_id) if node.aux_node_id is not None else 0
            struct.pack_into(
                "<BBHHBBII",
                buf,
                o,
                OP_SWITCH,
                0x05,
                sid,
                node.switch_instance & 0xFFFF,
                len(node.children),
                node.switch_state & 0xFF,
                node.switch_extra & 0xFFFFFFFF,
                aux_val,
            )
            for i, cid in enumerate(node.children):
                struct.pack_into("<I", buf, o + 0x10 + 4 * i, ptr_of(cid))
        elif op == OP_ZONE:
            if len(node.children) != 2:
                raise ValueError(f"Zone node {nid} must have exactly 2 children (outside, inside)")
            vptrs = zone_vol_ptrs.get(nid, [])
            struct.pack_into(
                "<BBHBBBBII",
                buf,
                o,
                OP_ZONE,
                0x05,
                sid,
                node.flags & 0xFF,
                0,
                len(vptrs) & 0xFF,
                0,
                ptr_of(node.children[0]),
                ptr_of(node.children[1]),
            )
            for i, vp in enumerate(vptrs):
                struct.pack_into("<I", buf, o + 0x10 + 4 * i, vp)
        elif op == OP_SCALE:
            if len(node.children) > 65535:
                raise ValueError(f"Scale node {nid} has {len(node.children)} children (max 65535)")
            struct.pack_into(
                "<BBHHH",
                buf,
                o,
                OP_SCALE,
                0x03,
                sid,
                node.scale_shift & 0xFFFF,
                len(node.children),
            )
            for i, cid in enumerate(node.children):
                struct.pack_into("<I", buf, o + 0x08 + 4 * i, ptr_of(cid))
        elif op == OP_HEIGHTFIELD:
            if len(node.children) > 255:
                raise ValueError(f"Heightfield node {nid} has {len(node.children)} children (max 255)")
            struct.pack_into(
                "<BBHIHBB",
                buf,
                o,
                OP_HEIGHTFIELD,
                0x04,
                sid,
                hf_ptrs[nid],
                0,
                len(node.children),
                0,
            )
            for i, cid in enumerate(node.children):
                struct.pack_into("<I", buf, o + 0x0C + 4 * i, ptr_of(cid))
        elif op in (OP_LEAF6, OP_LEAF7, OP_LEAF8, OP_VOLUME):
            raw = node.raw_payload
            if raw:
                buf[o : o + len(raw)] = raw
            buf[o] = op
            # Ensure visited mark is never pre-set to 0xFE so ow_dpc_fixup always processes it.
            if buf[o + 1] == 0xFE:
                buf[o + 1] = 0x00
            struct.pack_into("<H", buf, o + 2, sid)
            aux_off = _AUX_PTR_OFFSET.get(op)
            if aux_off is not None:
                aux_val = ptr_of(node.aux_node_id) if node.aux_node_id is not None else 0
                struct.pack_into("<I", buf, o + aux_off, aux_val)

    # Emit root list
    root_list_blob = struct.pack(
        f"<I{len(dpc.roots)}I", len(dpc.roots), *(ptr_of(r) for r in dpc.roots)
    )
    roots_ptr = alloc(root_list_blob)

    # Write 0x18-byte file header
    struct.pack_into(
        "<4s5I",
        buf,
        0,
        DPC_MAGIC,
        dpc.version,
        timestamp,
        base,
        dpc.root_shift,
        roots_ptr,
    )
    return bytes(buf)


def evaluate_instances(
    dpc: DpcFile,
    *,
    inside: bool = True,
    pose: dict[str, Any] | None = None,
    include_hidden: bool = False,
    all_lod_bands: bool = False,
) -> list[EvaluatedInstance]:
    """Walk the `.DPC` hierarchy and evaluate visible mesh instances in root AND bone-local space.

    Matches `render_hierarchy` (`0x4DDB1C`) and `motion_apply` (`0x4159AC`).
    `pose` may be `{"angles": {bone: (ax, ay, az)}, "root": (rx, ry, rz)}`.
    """
    ident = np.eye(3, dtype=np.float64)
    zero = np.zeros(3, dtype=np.float64)
    out: list[EvaluatedInstance] = []
    # (nid, w_rot, w_move, w_scale, shift, bones, b_rot, b_move, b_scale)
    stack: list[
        tuple[int, np.ndarray, np.ndarray, float, int, tuple[int, ...], np.ndarray, np.ndarray, float]
    ] = [
        (rid, ident, zero, 1.0, dpc.root_shift, (), ident, zero, 1.0)
        for rid in reversed(dpc.roots)
    ]

    while stack:
        nid, rot, move, scale, shift, bones, brot, bmove, bscale = stack.pop()
        node = dpc.nodes[nid]
        if not include_hidden and node.is_hidden:
            continue
        op = node.opcode
        if op == OP_MESH:
            if node.mesh is not None:
                out.append(
                    EvaluatedInstance(
                        node_id=nid,
                        mesh=node.mesh,
                        rotation=rot,
                        translation=move,
                        scale=scale,
                        shift=shift,
                        bone_ancestors=bones,
                        bone_local_rotation=brot,
                        bone_local_translation=bmove,
                        bone_local_scale=bscale,
                    )
                )
            continue

        kids = list(node.children)
        next_rot = rot
        next_move = move
        next_scale = scale
        next_shift = shift
        next_bones = bones
        next_brot = brot
        next_bmove = bmove
        next_bscale = bscale

        if op == OP_LOD:
            if node.lod_bands and not all_lod_bands:
                nearest = min(node.lod_bands, key=lambda b: (b.near, b.far))
                kids = [nearest.child_id]
        elif op == OP_ANIMATION:
            idx = node.anim_frame
            kids = kids[idx : idx + 1] if 0 <= idx < len(kids) else []
        elif op == OP_SWITCH:
            idx = node.switch_state
            kids = kids[idx : idx + 1] if 0 <= idx < len(kids) else []
        elif op == OP_ZONE:
            kids = kids[1:2] if inside else kids[:1]
        elif op == OP_SCALE:
            factor = 2.0 ** (shift - node.scale_shift)
            next_scale = scale * factor
            next_bscale = bscale * factor
            next_shift = node.scale_shift
        elif op == OP_TRANSLATION:
            t = np.array(node.translation, dtype=np.float64)
            next_move = move + scale * (rot @ t)
            next_bmove = bmove + bscale * (brot @ t)
        elif op == OP_TRANSFORM:
            t = np.array(node.translation, dtype=np.float64)
            local = node.rotation_matrix()
            bone = node.bone
            if pose and bone in pose.get("angles", {}):
                local = angles_to_rotation_matrix(*pose["angles"][bone])
                if bone == 1 and "root" in pose:
                    t = np.array(pose["root"], dtype=np.float64)
            next_move = move + scale * (rot @ t)
            next_rot = rot @ local
            if bone > 0:
                next_bones = bones + (bone,)
                # Reset local accumulator right below this bone transform
                next_brot = ident
                next_bmove = zero
                next_bscale = 1.0
            else:
                next_bmove = bmove + bscale * (brot @ t)
                next_brot = brot @ local

        for cid in reversed(kids):
            stack.append(
                (cid, next_rot, next_move, next_scale, next_shift, next_bones, next_brot, next_bmove, next_bscale)
            )
    return out


def export_obj(
    dpc: DpcFile,
    out_path: str | Path,
    *,
    tpc: TpcFile | None = None,
    pose: dict[str, Any] | None = None,
    inside: bool = True,
    source_name: str = "model.dpc",
) -> dict[str, Any]:
    """Export evaluated `.DPC` meshes to Wavefront OBJ (+ optional MTL & PNG textures)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {source_name}: exported by blender-outwars; file units, +Z up"]
    if tpc is not None:
        lines.append(f"mtllib {out.stem}.mtl")

    base_v = 1
    base_vt = 1
    base_n = 1
    face_count = 0
    materials: dict[str, list[str]] = {}
    used_textures: set[int] = set()
    current_mat: str | None = None

    found = evaluate_instances(dpc, inside=inside, pose=pose)
    for inst in found:
        mesh = inst.mesh
        sid_tag = f"_id{mesh.special_id}" if mesh.special_id else ""
        lines.append(f"o mesh_{inst.node_id:04d}{sid_tag}")
        rot = inst.rotation
        move = inst.translation
        scale = inst.scale

        for poly, corners, uvs, normals in mesh.iter_faces_ccw():
            for corner in corners:
                v = scale * (rot @ np.array(corner, dtype=np.float64)) + move
                lines.append(f"v {v[0]:.3f} {v[1]:.3f} {v[2]:.3f}")
            if normals is None:
                normals = [tuple(c / 4096.0 for c in poly.normal)]
            for n in normals:
                rn = rot @ np.array(n, dtype=np.float64)
                lines.append(f"vn {rn[0]:.5f} {rn[1]:.5f} {rn[2]:.5f}")

            textured = (
                tpc is not None
                and poly.texture is not None
                and 0 <= poly.texture < len(tpc.textures)
                and uvs is not None
            )
            if tpc is not None:
                mat = _obj_material(poly, textured, tpc, out.stem, materials, used_textures)
                if mat != current_mat:
                    lines.append(f"usemtl {mat}")
                    current_mat = mat

            if textured and tpc is not None and poly.texture is not None and uvs is not None:
                tex = tpc.textures[poly.texture]
                for u, v in uvs:
                    lines.append(f"vt {(u + 0.5) / tex.width:.6f} {1.0 - (v + 0.5) / tex.height:.6f}")

            refs = []
            for i in range(len(corners)):
                vt = str(base_vt + i) if textured else ""
                vn = str(base_n + (i if len(normals) > 1 else 0))
                refs.append(f"{base_v + i}/{vt}/{vn}")
            lines.append("f " + " ".join(refs))
            base_v += len(corners)
            if textured:
                base_vt += len(corners)
            base_n += len(normals)
            face_count += 1

    out.write_text("\n".join(lines) + "\n", encoding="ascii")
    written_files = [str(out)]
    if tpc is not None:
        mtl_lines = [f"# {source_name}: materials from paired .tpc"]
        for mat_name, body in sorted(materials.items()):
            mtl_lines.append(f"newmtl {mat_name}")
            mtl_lines.extend(body)
            mtl_lines.append("")
        mtl_path = out.with_suffix(".mtl")
        mtl_path.write_text("\n".join(mtl_lines), encoding="ascii")
        written_files.append(str(mtl_path))
        for ti in sorted(used_textures):
            png_path = out.parent / f"{out.stem}_t{ti:03d}.png"
            write_png(png_path, tpc.rgba_array(ti))
            written_files.append(str(png_path))

    return {
        "obj_path": str(out),
        "mesh_instances": len(found),
        "faces": face_count,
        "textures": len(used_textures),
        "written_files": written_files,
    }


def _obj_material(
    poly: DpcPolygon,
    textured: bool,
    tpc: TpcFile,
    stem: str,
    materials: dict[str, list[str]],
    used_textures: set[int],
) -> str:
    semi = poly.is_semi_transparent
    if textured and poly.texture is not None:
        ti = poly.texture
        used_textures.add(ti)
        name = f"t{ti:03d}" + (f"_blend{poly.blend}" if semi else "")
        if name not in materials:
            png = f"{stem}_t{ti:03d}.png"
            body = ["Kd 1 1 1", f"map_Kd {png}"]
            if tpc.textures[ti].is_see_through:
                body.append(f"map_d {png}")
            if semi:
                body.insert(0, "d 0.5" if poly.blend == 0 else "d 0.5  # additive blend")
            materials[name] = body
        return name
    c = poly.colour & 0xFFFFFF
    name = f"c{c:06x}" + ("_semi" if semi else "")
    if name not in materials:
        r, g, b = (c >> 16) & 255, (c >> 8) & 255, c & 255
        body = [f"Kd {r / 255.0:.4f} {g / 255.0:.4f} {b / 255.0:.4f}"]
        if semi:
            body.append("d 0.5")
        materials[name] = body
    return name


def build_simple_mesh_dpc(
    vertices: Iterable[tuple[int, int, int]],
    faces: Iterable[tuple[int, ...]],
    *,
    special_id: int = 1000,
    root_shift: int = DPC_DEFAULT_SHIFT,
    texture_index: int | None = None,
    uvs_per_face: Iterable[list[tuple[int, int]]] | None = None,
    colour: int = 0xFFFFFF,
    timestamp: int = 0,
) -> DpcFile:
    """Convenience constructor for building a valid single-mesh `.DPC` programmatically."""
    v_arr = np.asarray(list(vertices), dtype="<i2").reshape((-1, 3))
    face_list = list(faces)
    uv_list = list(uvs_per_face) if uvs_per_face is not None else [None] * len(face_list)
    polygons: list[DpcPolygon] = []

    for f_idx, f in enumerate(face_list):
        if len(f) not in (3, 4):
            raise ValueError(f"Face {f_idx} must have 3 or 4 vertices, got {len(f)}")
        pts = v_arr[list(f)].astype(np.float64)
        e1 = pts[1] - pts[0]
        e2 = pts[2] - pts[0]
        n = np.cross(e1, e2)
        mag = float(np.linalg.norm(n))
        if mag > 1e-9:
            n = n / mag
        else:
            n = np.array([0.0, 0.0, 1.0])
        n_fixed = tuple(int(round(c * 4096.0)) for c in n)

        if len(f) == 3:
            cw_slots = (int(f[0]), int(f[2]), int(f[1]), 0)
            kind = POLY_TRIANGLE
            cmd = 0x20 | (CMD_TEXTURED if texture_index is not None else 0)
            uv_src = uv_list[f_idx]
            uvs = (
                [uv_src[0], uv_src[2], uv_src[1]]
                if uv_src
                else ([(0, 0), (31, 0), (31, 31)] if texture_index is not None else [])
            )
        else:
            cw_slots = (int(f[0]), int(f[3]), int(f[2]), int(f[1]))
            kind = POLY_QUAD
            cmd = 0x20 | CMD_QUAD | (CMD_TEXTURED if texture_index is not None else 0)
            uv_src = uv_list[f_idx]
            uvs = (
                [uv_src[0], uv_src[3], uv_src[2], uv_src[1]]
                if uv_src
                else ([(0, 0), (0, 31), (31, 31), (31, 0)] if texture_index is not None else [])
            )

        polygons.append(
            DpcPolygon(
                poly_type=kind,
                slots=cw_slots,
                normal=n_fixed,
                command=cmd,
                colour=colour,
                uvs=uvs,
                texture=texture_index,
            )
        )

    sphere = compute_bounding_sphere(v_arr)
    mesh = DpcMesh(vertices=v_arr, polygons=polygons, sphere=sphere, special_id=special_id)
    root = DpcNode(node_id=0, opcode=OP_GROUP, special_id=special_id, children=[1], sphere=sphere)
    mesh_node = DpcNode(node_id=1, opcode=OP_MESH, special_id=special_id, mesh=mesh)
    return DpcFile(
        roots=[0],
        nodes={0: root, 1: mesh_node},
        root_shift=root_shift,
        timestamp=timestamp or int(time.time()),
    )
