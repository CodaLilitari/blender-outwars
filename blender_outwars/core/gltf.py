# SPDX-License-Identifier: GPL-3.0-or-later
"""glTF 2.0 (`.glb` and `.gltf`) exporter for OpenOutwars Enhanced Renderer models.

Converts evaluated `.DPC` models (+ paired `.TPC` textures and optional `.MC`
animations) into self-contained glTF 2.0 assets:
- Converts Outwars right-handed +Z-up coordinates into glTF 2.0 +Y-up:
  `(x, y, z)_outwars -> (x, z, -y)_gltf` (proper rotation det=+1, preserving CCW winding).
- Embeds paired `.TPC` textures as PNG images inside the binary buffer (`bufferView`
  with `mimeType: "image/png"`) with proper `ALPHA_MODE` (`MASK` for `0x10` see-through,
  `BLEND` for semi-transparent polygons, `OPAQUE` otherwise) and `NEAREST` vs `LINEAR`
  samplers matching `0x80` (`FLAG_NO_FILTER`) and `REPEAT` vs `CLAMP_TO_EDGE` matching
  the polygon repeat bit (`+0x00` bit 7).
- When a `MotionFile` + marine skeleton is supplied, emits an `OW_SkeletonFixer` root
  carrying the exact accumulated `(_ZUP_TO_YUP @ fixer_rot, fixer_trans * unit_scale,
  fixer_scale)` transform, emits `bone1..bone18` beneath it with their bind transforms,
  AND rigidly attaches each bone's mesh directly to its owning bone node in bone-local
  coordinates so `animations[0]` drives the entire marine mesh in exact engine alignment!
- Omits `"buffers"`, `"bufferViews"`, and `"accessors"` when the binary payload is empty
  so empty models remain 100% compliant with glTF 2.0 (`byteLength` minimum 1).
"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import struct
from typing import Any
import zlib

import numpy as np

from .dpc import (
    DpcFile,
    EvaluatedInstance,
    angles_to_rotation_matrix,
    evaluate_instances,
)
from .motion import DEFAULT_FRAME_TIME, MotionFile, extract_skeleton_info
from .tpc import TpcFile

GLTF_MAGIC = 0x46546C67
GLTF_VERSION = 2
GLB_CHUNK_JSON = 0x4E4F534A
GLB_CHUNK_BIN = 0x004E4942

# Outwars (+Z up) -> glTF (+Y up): (x, y, z) -> (x, z, -y); det = +1.
_ZUP_TO_YUP = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)


def _rgba_to_png_bytes(rgba: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    h, w, _ = arr.shape

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body))
            + kind
            + body
            + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
        )

    rows = np.empty((h, w * 4 + 1), dtype=np.uint8)
    rows[:, 0] = 0
    rows[:, 1:] = arr.reshape((h, w * 4))
    compressed = zlib.compress(rows.tobytes(), level=6)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", compressed) + chunk(b"IEND", b"")


def _mat3_to_quat_xyzw(m: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 proper rotation matrix to normalized glTF quaternion `[x, y, z, w]`."""
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + m[1, 1] - m[0, 0] - m[2, 2])) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + m[2, 2] - m[0, 0] - m[1, 1])) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    mag = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    return (x / mag, y / mag, z / mag, w / mag)


def build_gltf_document(
    dpc: DpcFile,
    *,
    tpc: TpcFile | None = None,
    pose: dict[str, Any] | None = None,
    motion: MotionFile | None = None,
    frame_time: float = DEFAULT_FRAME_TIME,
    inside: bool = True,
    unit_scale: float = 1.0 / 32.0,
    source_name: str = "model.dpc",
) -> tuple[dict[str, Any], bytes, dict[str, Any]]:
    """Build a glTF 2.0 JSON dict + binary buffer + summary metadata."""
    bin_buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []
    textures_gltf: list[dict[str, Any]] = []
    images_gltf: list[dict[str, Any]] = []
    samplers_gltf: list[dict[str, Any]] = []

    def append_view(raw: bytes, target: int | None = None) -> int:
        pad = (-len(bin_buf)) & 3
        if pad:
            bin_buf.extend(b"\x00" * pad)
        offset = len(bin_buf)
        bin_buf.extend(raw)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        return idx

    def append_accessor(
        arr: np.ndarray,
        component_type: int,
        acc_type: str,
        *,
        target: int | None = None,
        with_minmax: bool = False,
    ) -> int:
        raw = np.ascontiguousarray(arr).tobytes()
        bv = append_view(raw, target=target)
        acc: dict[str, Any] = {
            "bufferView": bv,
            "componentType": component_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if with_minmax and len(arr) > 0:
            if arr.ndim == 1:
                acc["min"] = [float(arr.min())]
                acc["max"] = [float(arr.max())]
            else:
                acc["min"] = [float(v) for v in arr.min(axis=0)]
                acc["max"] = [float(v) for v in arr.max(axis=0)]
        idx = len(accessors)
        accessors.append(acc)
        return idx

    sampler_map: dict[tuple[bool, bool], int] = {}

    def get_sampler(nearest: bool, repeats: bool) -> int:
        key = (nearest, repeats)
        if key not in sampler_map:
            wrap = 10497 if repeats else 33071
            filt = 9728 if nearest else 9729
            sampler_map[key] = len(samplers_gltf)
            samplers_gltf.append(
                {"magFilter": filt, "minFilter": filt, "wrapS": wrap, "wrapT": wrap}
            )
        return sampler_map[key]

    image_map: dict[int, int] = {}
    tex_map: dict[tuple[int, bool, bool], int] = {}
    mat_map: dict[tuple[Any, ...], int] = {}

    def get_material(poly, has_uv: bool) -> int:
        semi = poly.is_semi_transparent
        if tpc is not None and has_uv and poly.texture is not None and 0 <= poly.texture < len(tpc.textures):
            ti = poly.texture
            tex_obj = tpc.textures[ti]
            nearest = tex_obj.is_unfiltered
            repeats = poly.repeats
            key = ("tex", ti, semi, poly.blend, repeats)
            if key in mat_map:
                return mat_map[key]
            if ti not in image_map:
                png_bytes = _rgba_to_png_bytes(tpc.rgba_array(ti))
                bv = append_view(png_bytes)
                image_map[ti] = len(images_gltf)
                images_gltf.append({"bufferView": bv, "mimeType": "image/png", "name": f"t{ti:03d}"})
            tkey = (ti, nearest, repeats)
            if tkey not in tex_map:
                tex_map[tkey] = len(textures_gltf)
                textures_gltf.append(
                    {"sampler": get_sampler(nearest, repeats), "source": image_map[ti]}
                )
            alpha_mode = "BLEND" if semi else ("MASK" if tex_obj.is_see_through else "OPAQUE")
            base_alpha = 0.5 if semi else 1.0
            mat: dict[str, Any] = {
                "name": f"t{ti:03d}" + (f"_b{poly.blend}" if semi else ""),
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": tex_map[tkey]},
                    "baseColorFactor": [1.0, 1.0, 1.0, base_alpha],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.9,
                },
                "alphaMode": alpha_mode,
                "doubleSided": False,
            }
            if alpha_mode == "MASK":
                mat["alphaCutoff"] = 0.5
            mat_map[key] = len(materials)
            materials.append(mat)
            return mat_map[key]

        c = poly.colour & 0xFFFFFF
        key = ("col", c, semi)
        if key in mat_map:
            return mat_map[key]
        r, g, b = ((c >> 16) & 255) / 255.0, ((c >> 8) & 255) / 255.0, (c & 255) / 255.0
        mat = {
            "name": f"c{c:06x}" + ("_semi" if semi else ""),
            "pbrMetallicRoughness": {
                "baseColorFactor": [r, g, b, 0.5 if semi else 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.9,
            },
            "alphaMode": "BLEND" if semi else "OPAQUE",
            "doubleSided": False,
        }
        mat_map[key] = len(materials)
        materials.append(mat)
        return mat_map[key]

    skel_info = extract_skeleton_info(dpc) if motion is not None else None
    has_rigged_anim = bool(
        motion is not None
        and skel_info is not None
        and skel_info.bones
        and motion.frame_count > 0
    )
    skel_bone_set = {sb.bone for sb in skel_info.bones} if (has_rigged_anim and skel_info) else set()

    # For rigged animation export, keep bind-pose local geometry under each bone node so
    # glTF `animations[0]` drives the mesh; otherwise bake `pose` (if any) into world space.
    instances_list = evaluate_instances(dpc, inside=inside, pose=None if has_rigged_anim else pose)

    total_triangles = 0
    total_vertices = 0
    total_primitives = 0

    def build_primitives_for_instances(
        insts: list[EvaluatedInstance], *, bone_local: bool
    ) -> list[dict[str, Any]]:
        nonlocal total_triangles, total_vertices, total_primitives
        prim_buckets: dict[int, dict[str, Any]] = {}

        for inst in insts:
            if bone_local:
                rot = inst.bone_local_rotation
                move = inst.bone_local_translation * unit_scale
                scale = inst.bone_local_scale * unit_scale
            else:
                rot = _ZUP_TO_YUP @ inst.rotation
                move = _ZUP_TO_YUP @ (inst.translation * unit_scale)
                scale = inst.scale * unit_scale

            for poly, corners, uvs, normals in inst.mesh.iter_faces_ccw():
                textured = (
                    tpc is not None
                    and poly.texture is not None
                    and 0 <= poly.texture < len(tpc.textures)
                    and uvs is not None
                )
                mat_idx = get_material(poly, textured)
                bucket = prim_buckets.setdefault(
                    mat_idx, {"pos": [], "norm": [], "uv": [], "idx": [], "has_uv": textured}
                )
                if textured:
                    bucket["has_uv"] = True

                base = len(bucket["pos"])
                if normals is None:
                    n_vec = tuple(c / 4096.0 for c in poly.normal)
                    face_normals = [n_vec] * len(corners)
                else:
                    face_normals = list(normals)

                tex_w = (
                    tpc.textures[poly.texture].width
                    if (textured and tpc is not None and poly.texture is not None)
                    else 1
                )
                tex_h = (
                    tpc.textures[poly.texture].height
                    if (textured and tpc is not None and poly.texture is not None)
                    else 1
                )

                for ci, corner in enumerate(corners):
                    v = scale * (rot @ np.array(corner, dtype=np.float64)) + move
                    n = rot @ np.array(face_normals[ci], dtype=np.float64)
                    n_mag = float(np.linalg.norm(n))
                    n = n / n_mag if n_mag > 1e-8 else np.array([0.0, 1.0, 0.0])
                    bucket["pos"].append((float(v[0]), float(v[1]), float(v[2])))
                    bucket["norm"].append((float(n[0]), float(n[1]), float(n[2])))
                    if textured and uvs is not None:
                        u, tv = uvs[ci]
                        bucket["uv"].append(((u + 0.5) / tex_w, (tv + 0.5) / tex_h))
                    else:
                        bucket["uv"].append((0.0, 0.0))

                if len(corners) == 3:
                    bucket["idx"].extend((base, base + 1, base + 2))
                    total_triangles += 1
                elif len(corners) == 4:
                    bucket["idx"].extend((base, base + 1, base + 2, base, base + 2, base + 3))
                    total_triangles += 2
                total_vertices += len(corners)

        primitives: list[dict[str, Any]] = []
        for mat_idx in sorted(prim_buckets.keys()):
            bucket = prim_buckets[mat_idx]
            if not bucket["idx"]:
                continue
            pos_arr = np.array(bucket["pos"], dtype="<f4")
            norm_arr = np.array(bucket["norm"], dtype="<f4")
            pos_acc = append_accessor(pos_arr, 5126, "VEC3", target=34962, with_minmax=True)
            norm_acc = append_accessor(norm_arr, 5126, "VEC3", target=34962)
            attrs: dict[str, int] = {"POSITION": pos_acc, "NORMAL": norm_acc}
            if bucket["has_uv"]:
                uv_arr = np.array(bucket["uv"], dtype="<f4")
                attrs["TEXCOORD_0"] = append_accessor(uv_arr, 5126, "VEC2", target=34962)
            idx_arr = np.array(bucket["idx"], dtype="<u4")
            idx_acc = append_accessor(idx_arr, 5125, "SCALAR", target=34963)
            primitives.append({"attributes": attrs, "indices": idx_acc, "material": mat_idx, "mode": 4})
        total_primitives += len(primitives)
        return primitives

    nodes: list[dict[str, Any]] = []
    meshes_gltf: list[dict[str, Any]] = []
    scene_roots: list[int] = []
    animations_gltf: list[dict[str, Any]] = []
    bound_bone_meshes = 0

    if has_rigged_anim and skel_info is not None and motion is not None:
        static_insts: list[EvaluatedInstance] = []
        per_bone_insts: dict[int, list[EvaluatedInstance]] = {}
        for inst in instances_list:
            owner_bone = inst.bone_ancestors[-1] if inst.bone_ancestors else None
            if owner_bone is not None and owner_bone in skel_bone_set:
                per_bone_insts.setdefault(owner_bone, []).append(inst)
            else:
                static_insts.append(inst)

        # Static non-bone attachments (if any, e.g. glider wing/backpack switches outside fixer)
        if static_insts:
            static_prims = build_primitives_for_instances(static_insts, bone_local=False)
            if static_prims:
                m_idx = len(meshes_gltf)
                meshes_gltf.append({"name": f"{Path(source_name).stem}_static", "primitives": static_prims})
                n_idx = len(nodes)
                nodes.append({"name": f"{Path(source_name).stem}_static", "mesh": m_idx})
                scene_roots.append(n_idx)

        # Skeleton fixer root carrying exact accumulated world rot/trans/scale into glTF +Y-up space.
        fixer_rot_gltf = _ZUP_TO_YUP @ skel_info.fixer_rotation
        fixer_trans_gltf = _ZUP_TO_YUP @ (skel_info.fixer_translation * unit_scale)
        fixer_scale = float(skel_info.fixer_scale)
        fixer_node_idx = len(nodes)
        fixer_node: dict[str, Any] = {
            "name": "OW_SkeletonFixer",
            "translation": [float(v) for v in fixer_trans_gltf],
            "rotation": list(_mat3_to_quat_xyzw(fixer_rot_gltf)),
            "scale": [fixer_scale, fixer_scale, fixer_scale],
        }
        nodes.append(fixer_node)
        scene_roots.append(fixer_node_idx)

        bone_node_idx: dict[int, int] = {}
        by_parent: dict[int, list[Any]] = {}
        for sb in skel_info.bones:
            by_parent.setdefault(sb.parent, []).append(sb)
            b_idx = len(nodes)
            bone_node_idx[sb.bone] = b_idx
            b_node: dict[str, Any] = {
                "name": f"bone{sb.bone}",
                "translation": [
                    float(sb.offset[0] * unit_scale),
                    float(sb.offset[1] * unit_scale),
                    float(sb.offset[2] * unit_scale),
                ],
                "rotation": list(_mat3_to_quat_xyzw(sb.bind_rotation_matrix())),
            }
            bone_insts = per_bone_insts.get(sb.bone)
            if bone_insts:
                bone_prims = build_primitives_for_instances(bone_insts, bone_local=True)
                if bone_prims:
                    m_idx = len(meshes_gltf)
                    meshes_gltf.append({"name": f"bone{sb.bone}_mesh", "primitives": bone_prims})
                    b_node["mesh"] = m_idx
                    bound_bone_meshes += 1
            nodes.append(b_node)

        root_bone_id = skel_info.bones[0].bone
        fixer_node["children"] = [bone_node_idx[root_bone_id]]
        for sb in skel_info.bones:
            kids = [bone_node_idx[c.bone] for c in by_parent.get(sb.bone, [])]
            if kids:
                nodes[bone_node_idx[sb.bone]]["children"] = kids

        times = np.arange(motion.frame_count, dtype="<f4") * np.float32(frame_time)
        time_acc = append_accessor(times, 5126, "SCALAR", with_minmax=True)

        anim_channels: list[dict[str, Any]] = []
        anim_samplers: list[dict[str, Any]] = []

        root_trans = np.array(
            [
                [c * unit_scale for c in motion.root_position(f)]
                for f in range(motion.frame_count)
            ],
            dtype="<f4",
        )
        t_out_acc = append_accessor(root_trans, 5126, "VEC3")
        t_sampler = len(anim_samplers)
        anim_samplers.append({"input": time_acc, "output": t_out_acc, "interpolation": "LINEAR"})
        anim_channels.append(
            {
                "sampler": t_sampler,
                "target": {"node": bone_node_idx[root_bone_id], "path": "translation"},
            }
        )

        for sb in skel_info.bones:
            quats = np.empty((motion.frame_count, 4), dtype="<f4")
            for f in range(motion.frame_count):
                ax, ay, az = (float(v) for v in motion.frames[f, sb.bone])
                rmat = angles_to_rotation_matrix(ax, ay, az)
                q = _mat3_to_quat_xyzw(rmat)
                if f > 0 and float(np.dot(quats[f - 1], q)) < 0.0:
                    q = (-q[0], -q[1], -q[2], -q[3])
                quats[f] = q
            q_out_acc = append_accessor(quats, 5126, "VEC4")
            q_sampler = len(anim_samplers)
            anim_samplers.append({"input": time_acc, "output": q_out_acc, "interpolation": "LINEAR"})
            anim_channels.append(
                {
                    "sampler": q_sampler,
                    "target": {"node": bone_node_idx[sb.bone], "path": "rotation"},
                }
            )

        animations_gltf.append(
            {
                "name": Path(motion.source_name).stem,
                "channels": anim_channels,
                "samplers": anim_samplers,
            }
        )
    else:
        primitives = build_primitives_for_instances(instances_list, bone_local=False)
        if primitives:
            meshes_gltf.append({"name": Path(source_name).stem, "primitives": primitives})
            nodes.append({"name": Path(source_name).stem, "mesh": 0})
            scene_roots.append(0)
        else:
            nodes.append({"name": Path(source_name).stem})
            scene_roots.append(0)

    pad = (-len(bin_buf)) & 3
    if pad:
        bin_buf.extend(b"\x00" * pad)

    gltf: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "blender-outwars 0.1.0",
            "extras": {
                "source": source_name,
                "outwars_special_id": dpc.special_id,
                "outwars_root_shift": dpc.root_shift,
                "unit_scale": unit_scale,
            },
        },
        "scene": 0,
        "scenes": [{"name": "OutwarsScene", "nodes": scene_roots}],
        "nodes": nodes,
    }
    # glTF 2.0 requires buffer.byteLength >= 1; omit buffer/view/accessor arrays when empty.
    if len(bin_buf) > 0:
        gltf["buffers"] = [{"byteLength": len(bin_buf)}]
        gltf["bufferViews"] = buffer_views
        gltf["accessors"] = accessors
    if meshes_gltf:
        gltf["meshes"] = meshes_gltf
    if materials:
        gltf["materials"] = materials
    if textures_gltf:
        gltf["textures"] = textures_gltf
    if images_gltf:
        gltf["images"] = images_gltf
    if samplers_gltf:
        gltf["samplers"] = samplers_gltf
    if animations_gltf:
        gltf["animations"] = animations_gltf

    summary = {
        "mesh_instances": len(instances_list),
        "primitives": total_primitives,
        "vertices": total_vertices,
        "triangles": total_triangles,
        "materials": len(materials),
        "textures": len(images_gltf),
        "animations": len(animations_gltf),
        "skeleton_bones": len(skel_info.bones) if (has_rigged_anim and skel_info) else 0,
        "bound_bone_meshes": bound_bone_meshes,
        "binary_bytes": len(bin_buf),
    }
    return gltf, bytes(bin_buf), summary


def export_gltf(
    dpc: DpcFile,
    out_path: str | Path,
    *,
    tpc: TpcFile | None = None,
    pose: dict[str, Any] | None = None,
    motion: MotionFile | None = None,
    frame_time: float = DEFAULT_FRAME_TIME,
    inside: bool = True,
    unit_scale: float = 1.0 / 32.0,
    source_name: str = "model.dpc",
) -> dict[str, Any]:
    """Export `.DPC` (+ optional `.TPC` & `.MC`) to `.glb` (binary) or `.gltf` (embedded JSON)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    gltf, bin_bytes, summary = build_gltf_document(
        dpc,
        tpc=tpc,
        pose=pose,
        motion=motion,
        frame_time=frame_time,
        inside=inside,
        unit_scale=unit_scale,
        source_name=source_name,
    )

    if out.suffix.lower() == ".glb":
        json_bytes = json.dumps(gltf, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        j_pad = (-len(json_bytes)) & 3
        if j_pad:
            json_bytes += b" " * j_pad
        b_pad = (-len(bin_bytes)) & 3
        if b_pad:
            bin_bytes += b"\x00" * b_pad
        total_len = 12 + 8 + len(json_bytes) + (8 + len(bin_bytes) if bin_bytes else 0)
        parts = [
            struct.pack("<III", GLTF_MAGIC, GLTF_VERSION, total_len),
            struct.pack("<II", len(json_bytes), GLB_CHUNK_JSON),
            json_bytes,
        ]
        if bin_bytes:
            parts.append(struct.pack("<II", len(bin_bytes), GLB_CHUNK_BIN))
            parts.append(bin_bytes)
        out.write_bytes(b"".join(parts))
        fmt = "glb"
    else:
        if bin_bytes and "buffers" in gltf:
            gltf["buffers"][0]["uri"] = (
                "data:application/octet-stream;base64,"
                + base64.b64encode(bin_bytes).decode("ascii")
            )
        out.write_text(json.dumps(gltf, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        fmt = "gltf"

    return {
        "output_path": str(out),
        "format": fmt,
        "file_size": out.stat().st_size,
        **summary,
    }
