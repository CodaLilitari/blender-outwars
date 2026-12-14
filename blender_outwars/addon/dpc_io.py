# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 4.2+ `bpy` import/export for Outwars `.DPC` models and `.TPC` textures."""
from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from ..core.dpc import (
    CMD_QUAD,
    CMD_SEMI_TRANSPARENT,
    CMD_SMOOTH,
    CMD_TEXTURED,
    DPC_DEFAULT_SHIFT,
    DpcFile,
    DpcMesh,
    DpcNode,
    DpcPolygon,
    OP_GROUP,
    OP_MESH,
    OP_TRANSFORM,
    POLY_QUAD,
    POLY_TRIANGLE,
    compute_bounding_sphere,
    evaluate_instances,
    parse_dpc,
    rotation_matrix_to_fixed_columns,
    write_dpc,
)
from ..core.tpc import (
    FLAG_8BPP,
    FLAG_NO_FILTER,
    FLAG_OWN_PALETTE,
    FLAG_SEE_THROUGH,
    TpcFile,
    TpcTexture,
    encode_rgba_to_tpc_texture,
    parse_tpc,
    write_tpc,
)


def _require_bpy():
    try:
        import bpy  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Blender's `bpy` module is required for scene import/export. "
            "Use `blender_outwars.core` or `blender_outwars.audits` outside Blender."
        ) from exc
    return bpy


def find_paired_tpc(dpc_path: str | Path) -> Path | None:
    """Case-insensitively locate `<stem>.tpc` beside `<stem>.dpc`."""
    dp = Path(dpc_path)
    want = dp.stem.lower() + ".tpc"
    if not dp.parent.is_dir():
        return None
    for cand in dp.parent.iterdir():
        if cand.is_file() and cand.name.lower() == want:
            return cand
    return None


def _build_blender_material(
    bpy: Any,
    name: str,
    *,
    tpc: TpcFile | None,
    tex_index: int | None,
    colour: int,
    semi_transparent: bool,
    image_cache: dict[int, Any],
) -> Any:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF") or nt.nodes.new("ShaderNodeBsdfPrincipled")

    if tpc is not None and tex_index is not None and 0 <= tex_index < len(tpc.textures):
        tex_obj = tpc.textures[tex_index]
        if tex_index not in image_cache:
            rgba = tpc.rgba_array(tex_index)
            # Flip vertically for Blender image buffer (bottom row first)
            flipped = np.flipud(rgba).astype(np.float32) / 255.0
            img = bpy.data.images.new(
                name=f"ow_t{tex_index:03d}",
                width=tex_obj.width,
                height=tex_obj.height,
                alpha=True,
            )
            img.pixels.foreach_set(flipped.ravel())
            if hasattr(img, "pack"):
                img.pack()
            image_cache[tex_index] = img

        img_node = nt.nodes.new("ShaderNodeTexImage")
        img_node.image = image_cache[tex_index]
        if tex_obj.is_unfiltered:
            img_node.interpolation = "Closest"
        nt.links.new(img_node.outputs["Color"], bsdf.inputs["Base Color"])
        if tex_obj.is_see_through or semi_transparent:
            nt.links.new(img_node.outputs["Alpha"], bsdf.inputs["Alpha"])
        mat["outwars_texture_index"] = int(tex_index)
        mat["outwars_tpc_flags"] = int(tex_obj.flags)
    else:
        r = ((colour >> 16) & 255) / 255.0
        g = ((colour >> 8) & 255) / 255.0
        b = (colour & 255) / 255.0
        bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
        if semi_transparent:
            bsdf.inputs["Alpha"].default_value = 0.5

    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.9
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.1
    mat["outwars_semi_transparent"] = bool(semi_transparent)
    return mat


def import_dpc_to_blender(
    context: Any,
    dpc_path: str | Path,
    *,
    tpc_path: str | Path | None = None,
    unit_scale: float = 1.0 / 32.0,
    inside_zones: bool = True,
    pose: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Import a `.DPC` model (+ paired `.TPC`) into the active Blender scene."""
    bpy = _require_bpy()
    dp = Path(dpc_path)
    dpc = parse_dpc(dp.read_bytes())

    tp = Path(tpc_path) if tpc_path else find_paired_tpc(dp)
    tpc = parse_tpc(tp.read_bytes()) if tp and tp.is_file() else None

    col = bpy.data.collections.new(f"OW_{dp.stem}")
    context.scene.collection.children.link(col)

    root_empty = bpy.data.objects.new(f"OW_Root_{dp.stem}", None)
    root_empty["outwars_special_id"] = int(dpc.special_id)
    root_empty["outwars_root_shift"] = int(dpc.root_shift)
    root_empty["outwars_unit_scale"] = float(unit_scale)
    col.objects.link(root_empty)

    mat_cache: dict[tuple[Any, ...], Any] = {}
    img_cache: dict[int, Any] = {}
    instances = evaluate_instances(dpc, inside=inside_zones, pose=pose)
    created_objects = 0
    total_faces = 0

    for inst_idx, inst in enumerate(instances):
        verts: list[tuple[float, float, float]] = []
        faces: list[tuple[int, ...]] = []
        face_uvs: list[list[tuple[float, float]]] = []
        face_mats: list[int] = []
        face_smooth: list[bool] = []
        obj_materials: list[Any] = []
        obj_mat_slot: dict[tuple[Any, ...], int] = {}

        rot = inst.rotation
        move = inst.translation * unit_scale
        scale = inst.scale * unit_scale

        for poly, corners, uvs, _normals in inst.mesh.iter_faces_ccw():
            base_v = len(verts)
            for corner in corners:
                v = scale * (rot @ np.array(corner, dtype=np.float64)) + move
                verts.append((float(v[0]), float(v[1]), float(v[2])))
            faces.append(tuple(range(base_v, base_v + len(corners))))
            total_faces += 1
            face_smooth.append(poly.is_smooth)

            textured = (
                tpc is not None
                and poly.texture is not None
                and 0 <= poly.texture < len(tpc.textures)
                and uvs is not None
            )
            if textured and tpc is not None and poly.texture is not None and uvs is not None:
                tex_obj = tpc.textures[poly.texture]
                face_uvs.append(
                    [((u + 0.5) / tex_obj.width, 1.0 - (v + 0.5) / tex_obj.height) for u, v in uvs]
                )
                mkey = ("tex", poly.texture, poly.is_semi_transparent)
            else:
                face_uvs.append([(0.0, 0.0)] * len(corners))
                mkey = ("col", poly.colour & 0xFFFFFF, poly.is_semi_transparent)

            if mkey not in obj_mat_slot:
                if mkey not in mat_cache:
                    mname = (
                        f"{dp.stem}_t{mkey[1]:03d}"
                        if mkey[0] == "tex"
                        else f"{dp.stem}_c{mkey[1]:06x}"
                    )
                    mat_cache[mkey] = _build_blender_material(
                        bpy,
                        mname,
                        tpc=tpc,
                        tex_index=mkey[1] if mkey[0] == "tex" else None,
                        colour=mkey[1] if mkey[0] == "col" else 0xFFFFFF,
                        semi_transparent=bool(mkey[2]),
                        image_cache=img_cache,
                    )
                obj_mat_slot[mkey] = len(obj_materials)
                obj_materials.append(mat_cache[mkey])
            face_mats.append(obj_mat_slot[mkey])

        if not faces:
            continue

        m_name = f"{dp.stem}_mesh_{inst_idx:04d}"
        me = bpy.data.meshes.new(m_name)
        me.from_pydata(verts, [], faces)
        for mat in obj_materials:
            me.materials.append(mat)
        for fi, poly_bl in enumerate(me.polygons):
            poly_bl.material_index = face_mats[fi]
            poly_bl.use_smooth = face_smooth[fi]

        if hasattr(me, "uv_layers"):
            uv_layer = me.uv_layers.new(name="UVMap")
            loop_idx = 0
            for uv_corners in face_uvs:
                for u, v in uv_corners:
                    uv_layer.data[loop_idx].uv = (u, v)
                    loop_idx += 1

        me.update()
        obj = bpy.data.objects.new(m_name, me)
        obj.parent = root_empty
        obj["outwars_opcode"] = OP_MESH
        obj["outwars_special_id"] = int(inst.mesh.special_id)
        if inst.bone_ancestors:
            obj["outwars_bone"] = int(inst.bone_ancestors[-1])
        col.objects.link(obj)
        created_objects += 1

    return {
        "collection": col.name,
        "root_object": root_empty.name,
        "mesh_objects": created_objects,
        "faces": total_faces,
        "materials": len(mat_cache),
        "textures": len(img_cache),
    }


def export_blender_to_dpc(
    context: Any,
    dpc_path: str | Path,
    *,
    tpc_path: str | Path | None = None,
    unit_scale: float = 1.0 / 32.0,
    special_id: int = 1000,
    root_shift: int = DPC_DEFAULT_SHIFT,
    selected_only: bool = False,
) -> dict[str, Any]:
    """Export Blender mesh objects into a valid `.DPC` (+ optional `.TPC`) pair."""
    bpy = _require_bpy()
    objs = (
        list(context.selected_objects)
        if selected_only
        else list(context.scene.objects)
    )
    mesh_objs = [o for o in objs if getattr(o, "type", None) == "MESH"]
    if not mesh_objs:
        raise ValueError("No Blender MESH objects available to export")

    inv_scale = 1.0 / unit_scale if unit_scale else 1.0
    timestamp = int(time.time())
    tpc_textures: list[TpcTexture] = []
    img_to_tex_index: dict[str, int] = {}

    def register_material_texture(mat: Any) -> tuple[int | None, int, bool]:
        if mat is None:
            return None, 0xFFFFFF, False
        semi = bool(mat.get("outwars_semi_transparent", False))
        colour = 0xFFFFFF
        if getattr(mat, "use_nodes", False) and getattr(mat, "node_tree", None):
            for node in mat.node_tree.nodes:
                if node.type == "TEX_IMAGE" and getattr(node, "image", None) is not None:
                    img = node.image
                    key = img.name
                    if key not in img_to_tex_index:
                        w, h = int(img.size[0]), int(img.size[1])
                        if w > 0 and h > 0 and (w % 2 == 0):
                            buf = np.empty(w * h * 4, dtype=np.float32)
                            img.pixels.foreach_get(buf)
                            rgba = np.clip(np.round(buf.reshape((h, w, 4)) * 255.0), 0, 255).astype(np.uint8)
                            rgba = np.flipud(rgba)
                            flags = FLAG_8BPP | FLAG_OWN_PALETTE
                            if getattr(node, "interpolation", "") == "Closest":
                                flags |= FLAG_NO_FILTER
                            tex_idx = len(tpc_textures)
                            tpc_textures.append(encode_rgba_to_tpc_texture(rgba, index=tex_idx, flags=flags))
                            img_to_tex_index[key] = tex_idx
                    if key in img_to_tex_index:
                        return img_to_tex_index[key], colour, semi
                elif node.type == "BSDF_PRINCIPLED":
                    bc = node.inputs["Base Color"].default_value
                    r = int(max(0, min(255, round(bc[0] * 255))))
                    g = int(max(0, min(255, round(bc[1] * 255))))
                    b = int(max(0, min(255, round(bc[2] * 255))))
                    colour = (r << 16) | (g << 8) | b
        return None, colour, semi

    nodes: dict[int, DpcNode] = {}
    child_ids: list[int] = []
    all_pts: list[np.ndarray] = []
    next_nid = 1
    total_polys = 0

    for obj in mesh_objs:
        me = obj.data
        world_mat = np.array(obj.matrix_world, dtype=np.float64) if hasattr(obj, "matrix_world") else np.eye(4)
        raw_verts = []
        for v in me.vertices:
            p = world_mat @ np.array([v.co[0], v.co[1], v.co[2], 1.0], dtype=np.float64)
            q = np.clip(np.round(p[:3] * inv_scale), -32768, 32767).astype("<i2")
            raw_verts.append(q)
        v_arr = np.array(raw_verts, dtype="<i2").reshape((-1, 3))
        if len(v_arr) == 0:
            continue
        all_pts.append(v_arr)

        uv_layer = me.uv_layers.active.data if getattr(me, "uv_layers", None) and me.uv_layers.active else None
        polys: list[DpcPolygon] = []

        for bl_poly in me.polygons:
            vids = list(bl_poly.vertices)
            lids = list(bl_poly.loop_indices)
            mat = me.materials[bl_poly.material_index] if bl_poly.material_index < len(me.materials) else None
            tex_idx, colour, semi = register_material_texture(mat)

            # Fan-triangulate n-gons (>4 corners) into triangles; keep tris & quads native.
            if len(vids) == 3:
                chunks = [(vids, lids)]
            elif len(vids) == 4:
                chunks = [(vids, lids)]
            else:
                chunks = [
                    ([vids[0], vids[k], vids[k + 1]], [lids[0], lids[k], lids[k + 1]])
                    for k in range(1, len(vids) - 1)
                ]

            for cv, cl in chunks:
                pts = v_arr[cv].astype(np.float64)
                n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
                nmag = float(np.linalg.norm(n))
                n = n / nmag if nmag > 1e-9 else np.array([0.0, 0.0, 1.0])
                n_fixed = tuple(int(round(c * 4096.0)) for c in n)

                is_quad = len(cv) == 4
                order = (0, 3, 2, 1) if is_quad else (0, 2, 1)
                cw_slots = (
                    (cv[0], cv[3], cv[2], cv[1]) if is_quad else (cv[0], cv[2], cv[1], 0)
                )

                uvs: list[tuple[int, int]] = []
                repeats = False
                if tex_idx is not None and uv_layer is not None:
                    tex_obj = tpc_textures[tex_idx]
                    for idx_c in order:
                        u_f, v_f = uv_layer[cl[idx_c]].uv
                        u_px = int(round(u_f * tex_obj.width - 0.5))
                        v_px = int(round((1.0 - v_f) * tex_obj.height - 0.5))
                        if u_px < 0 or v_px < 0 or u_px >= tex_obj.width or v_px >= tex_obj.height:
                            repeats = True
                        uvs.append((max(0, min(65535, u_px)), max(0, min(65535, v_px))))
                elif tex_idx is not None:
                    tex_obj = tpc_textures[tex_idx]
                    w1, h1 = max(0, tex_obj.width - 1), max(0, tex_obj.height - 1)
                    uvs = [(0, 0), (0, h1), (w1, h1), (w1, 0)][: len(order)]

                cmd = 0x20
                if is_quad:
                    cmd |= CMD_QUAD
                if tex_idx is not None:
                    cmd |= CMD_TEXTURED
                if semi:
                    cmd |= CMD_SEMI_TRANSPARENT

                polys.append(
                    DpcPolygon(
                        poly_type=POLY_QUAD if is_quad else POLY_TRIANGLE,
                        slots=cw_slots,
                        normal=n_fixed,
                        command=cmd,
                        colour=colour,
                        uvs=uvs,
                        texture=tex_idx,
                        repeats=repeats,
                    )
                )
                total_polys += 1

        mesh_sphere = compute_bounding_sphere(v_arr)
        dpc_mesh = DpcMesh(
            vertices=v_arr,
            polygons=polys,
            sphere=mesh_sphere,
            special_id=int(obj.get("outwars_special_id", 0)),
        )
        bone_id = int(obj.get("outwars_bone", 0))
        if bone_id > 0:
            mesh_nid = next_nid + 1
            nodes[next_nid] = DpcNode(
                node_id=next_nid,
                opcode=OP_TRANSFORM,
                bone=bone_id,
                rotation_fixed=rotation_matrix_to_fixed_columns(np.eye(3)),
                children=[mesh_nid],
            )
            nodes[mesh_nid] = DpcNode(
                node_id=mesh_nid,
                opcode=OP_MESH,
                special_id=dpc_mesh.special_id,
                mesh=dpc_mesh,
            )
            child_ids.append(next_nid)
            next_nid += 2
        else:
            nodes[next_nid] = DpcNode(
                node_id=next_nid,
                opcode=OP_MESH,
                special_id=dpc_mesh.special_id,
                mesh=dpc_mesh,
            )
            child_ids.append(next_nid)
            next_nid += 1

    merged_pts = np.vstack(all_pts) if all_pts else np.zeros((0, 3), dtype="<i2")
    root_sphere = compute_bounding_sphere(merged_pts)
    nodes[0] = DpcNode(
        node_id=0,
        opcode=OP_GROUP,
        special_id=special_id,
        children=child_ids,
        sphere=root_sphere,
    )

    dpc_file = DpcFile(
        roots=[0],
        nodes=nodes,
        root_shift=root_shift,
        timestamp=timestamp,
    )
    out_dpc = Path(dpc_path)
    out_dpc.parent.mkdir(parents=True, exist_ok=True)
    out_dpc.write_bytes(write_dpc(dpc_file))

    out_tpc_str: str | None = None
    if tpc_textures:
        tp = Path(tpc_path) if tpc_path else out_dpc.with_suffix(".tpc")
        tpc_file = TpcFile(textures=tpc_textures, timestamp=timestamp)
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_bytes(write_tpc(tpc_file))
        out_tpc_str = str(tp)

    return {
        "dpc_path": str(out_dpc),
        "tpc_path": out_tpc_str,
        "meshes": len(child_ids),
        "polygons": total_polys,
        "textures": len(tpc_textures),
    }
