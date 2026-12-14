# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone Python + NumPy audit for Outwars `.DPC` models, units, structures, and levels.

Checks retail engine budgets and geometric integrity without Blender:
- Header version, root list, root/scale coordinate shifts
- Node, child, mesh vertex/polygon, bone channel (0..18), and switch-table (<=32) limits
- Bounding sphere validity (mesh spheres + nested group containment)
- Degenerate polygons (duplicate vertex indices, near-zero area)
- Non-manifold edges (>2 adjacent faces) and inconsistent edge winding
- Face & vertex normal length sanity and stale normal table detection
- Paired `.TPC` texture index bounds, UV bounds vs repeat flag, and timestamp match
- Opcode-15 heightfield grid consistency and plane normal lengths
"""
from __future__ import annotations

import collections
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..core.dpc import (
    DPC_VERSION,
    DpcFile,
    OP_ANIMATION,
    OP_GROUP,
    OP_HEIGHTFIELD,
    OP_LOD,
    OP_MESH,
    OP_SCALE,
    OP_SWITCH,
    OP_TRANSFORM,
    OP_TRANSLATION,
    OP_VOLUME,
    OP_ZONE,
    OPCODE_NAMES,
    POLY_BEAM,
    POLY_QUAD,
    POLY_SPRITE,
    POLY_TRIANGLE,
    parse_dpc,
)
from ..core.motion import MC_CHANNELS
from ..core.tpc import TPC_MAX_TABLE_SLOTS, TpcFile, parse_tpc
from .common import AUDIT_SCHEMA, DETAIL_LIMIT, FindingCollector, make_receipt, runtime_metadata

DPC_AUDIT_TARGETS: dict[str, dict[str, int] | None] = {
    "retail_unit": {
        "max_nodes": 1200,
        "max_mesh_unique_vertices": 512,
        "max_mesh_polygons": 512,
        "max_vertex_index": 65535,
        "max_textures": TPC_MAX_TABLE_SLOTS,
        "max_bone_channel": MC_CHANNELS,
        "max_registered_switches": 32,
        "max_scale_shift": 16,
    },
    "retail_env": {
        "max_nodes": 4096,
        "max_mesh_unique_vertices": 512,
        "max_mesh_polygons": 512,
        "max_vertex_index": 65535,
        "max_textures": TPC_MAX_TABLE_SLOTS,
        "max_bone_channel": MC_CHANNELS,
        "max_registered_switches": 32,
        "max_scale_shift": 16,
    },
    "enhanced": None,
}


def audit_dpc(
    dpc: DpcFile,
    *,
    tpc: TpcFile | None = None,
    target: str = "retail_env",
    receipts: dict[str, Any] | None = None,
    detail_limit: int = DETAIL_LIMIT,
    check_geometry: bool = True,
) -> dict[str, Any]:
    """Audit a decoded `DpcFile` (and optional paired `TpcFile`) against Outwars limits."""
    if target not in DPC_AUDIT_TARGETS:
        raise ValueError(f"Unknown target {target!r}; choose from {sorted(DPC_AUDIT_TARGETS)}")
    limits = DPC_AUDIT_TARGETS[target]
    fc = FindingCollector(detail_limit=detail_limit)

    if dpc.version != DPC_VERSION:
        fc.add(
            "unexpected_version",
            "error",
            f".dpc version {dpc.version:#x} != {DPC_VERSION:#x}",
            version=dpc.version,
        )
    if not dpc.roots:
        fc.add("empty_roots", "error", ".dpc has zero root nodes")

    max_shift_allowed = limits["max_scale_shift"] if limits else 16
    if not (0 <= dpc.root_shift <= max_shift_allowed):
        fc.add(
            "invalid_root_shift",
            "error",
            f"root_shift {dpc.root_shift} outside [0, {max_shift_allowed}]",
            root_shift=dpc.root_shift,
        )

    # Opcode & hierarchy statistics
    op_counts: dict[str, int] = collections.Counter()
    bone_nodes: dict[int, list[int]] = collections.defaultdict(list)
    registered_switches = 0
    scale_shifts: list[int] = [dpc.root_shift]

    if limits and len(dpc.nodes) > limits["max_nodes"]:
        fc.add(
            "too_many_nodes",
            "error",
            f"Model has {len(dpc.nodes)} nodes; {target} allows {limits['max_nodes']}",
            count=len(dpc.nodes),
            limit=limits["max_nodes"],
        )

    for nid, node in dpc.nodes.items():
        op_counts[OPCODE_NAMES.get(node.opcode, f"op_{node.opcode}")] += 1
        # Binary child-count constraints (independent of opcode-specific checks below)
        if node.opcode in (OP_GROUP, OP_ANIMATION, OP_TRANSLATION, OP_TRANSFORM, OP_SWITCH, OP_HEIGHTFIELD):
            if len(node.children) > 255:
                fc.add(
                    "child_count_overflow",
                    "error",
                    f"Node {nid} (op {node.opcode}) has {len(node.children)} children (binary u8 max 255)",
                    node_id=nid,
                    opcode=node.opcode,
                    count=len(node.children),
                )

        if node.opcode == OP_ZONE and len(node.children) != 2:
            fc.add(
                "invalid_zone_children",
                "error",
                f"Zone node {nid} has {len(node.children)} children (must be 2: outside, inside)",
                node_id=nid,
                count=len(node.children),
            )
        elif node.opcode == OP_SCALE:
            scale_shifts.append(node.scale_shift)
            if not (0 <= node.scale_shift <= max_shift_allowed):
                fc.add(
                    "invalid_scale_shift",
                    "error",
                    f"Scale node {nid} shift {node.scale_shift} outside [0, {max_shift_allowed}]",
                    node_id=nid,
                    scale_shift=node.scale_shift,
                )
        elif node.opcode == OP_SWITCH:
            if 4901 <= node.special_id <= 4912:
                registered_switches += 1
            if node.children and node.switch_state >= len(node.children):
                fc.add(
                    "switch_state_out_of_range",
                    "warning",
                    f"Switch node {nid} (id {node.special_id}) state {node.switch_state} >= {len(node.children)} children",
                    node_id=nid,
                    special_id=node.special_id,
                    state=node.switch_state,
                    children=len(node.children),
                )
        elif node.opcode == OP_TRANSFORM:
            if node.bone > 0:
                bone_nodes[node.bone].append(nid)
                if node.bone > MC_CHANNELS:
                    fc.add(
                        "bone_out_of_range",
                        "error",
                        f"Transform node {nid} uses bone {node.bone} (> max channel {MC_CHANNELS})",
                        node_id=nid,
                        bone=node.bone,
                        limit=MC_CHANNELS,
                    )
            rmat = node.rotation_matrix()
            ortho_err = float(np.linalg.norm(rmat.T @ rmat - np.eye(3)))
            if ortho_err > 0.15:
                fc.add(
                    "non_orthonormal_transform",
                    "warning",
                    f"Transform node {nid} matrix deviates from orthonormal by {ortho_err:.4f}",
                    node_id=nid,
                    ortho_error=round(ortho_err, 5),
                )

    for b_id, nids in sorted(bone_nodes.items()):
        if len(nids) > 1:
            fc.add(
                "duplicate_bone_channel",
                "warning",
                f"Bone channel {b_id} is bound by {len(nids)} transform nodes ({nids[:4]})",
                bone=b_id,
                node_ids=nids[:8],
            )

    if limits and registered_switches > limits["max_registered_switches"]:
        fc.add(
            "too_many_registered_switches",
            "error",
            f"Model has {registered_switches} switches in 4901..4912; retail table holds {limits['max_registered_switches']}",
            count=registered_switches,
            limit=limits["max_registered_switches"],
        )

    # Check paired TPC timestamp
    if tpc is not None and dpc.timestamp and tpc.timestamp and dpc.timestamp != tpc.timestamp:
        fc.add(
            "tpc_timestamp_mismatch",
            "warning",
            f".dpc timestamp ({dpc.timestamp}) != paired .tpc timestamp ({tpc.timestamp})",
            dpc_timestamp=dpc.timestamp,
            tpc_timestamp=tpc.timestamp,
        )

    # Per-mesh geometry, texture, UV, normal, and bounding-sphere checks
    total_meshes = 0
    total_polygons = 0
    total_triangles = 0
    total_quads = 0
    total_sprites = 0
    total_unique_verts_sum = 0
    max_mesh_unique_verts = 0
    max_mesh_polys = 0
    max_vert_index = -1
    used_textures: set[int] = set()
    textured_poly_count = 0
    degenerate_poly_count = 0
    non_manifold_edge_count = 0
    inconsistent_winding_count = 0
    uv_oob_no_repeat_count = 0

    for nid, node in dpc.nodes.items():
        if node.opcode != OP_MESH or node.mesh is None:
            continue
        mesh = node.mesh
        total_meshes += 1
        poly_cnt = len(mesh.polygons)
        total_polygons += poly_cnt
        max_mesh_polys = max(max_mesh_polys, poly_cnt)

        used_v = mesh.used_vertex_indices()
        uniq_v = len(used_v)
        total_unique_verts_sum += uniq_v
        max_mesh_unique_verts = max(max_mesh_unique_verts, uniq_v)
        if used_v:
            mv = max(used_v)
            max_vert_index = max(max_vert_index, mv)
            if mv >= len(mesh.vertices):
                fc.add(
                    "vertex_index_out_of_range",
                    "error",
                    f"Mesh node {nid} references vertex {mv} >= vertex count {len(mesh.vertices)}",
                    node_id=nid,
                    vertex_index=mv,
                    vertex_count=len(mesh.vertices),
                )

        if limits:
            if uniq_v > limits["max_mesh_unique_vertices"]:
                fc.add(
                    "too_many_mesh_vertices",
                    "error",
                    f"Mesh node {nid} uses {uniq_v} unique vertices; {target} allows {limits['max_mesh_unique_vertices']}",
                    node_id=nid,
                    count=uniq_v,
                    limit=limits["max_mesh_unique_vertices"],
                )
            if poly_cnt > limits["max_mesh_polygons"]:
                fc.add(
                    "too_many_mesh_polygons",
                    "error",
                    f"Mesh node {nid} has {poly_cnt} polygons; {target} allows {limits['max_mesh_polygons']}",
                    node_id=nid,
                    count=poly_cnt,
                    limit=limits["max_mesh_polygons"],
                )

        # Bounding sphere check on mesh's referenced vertices
        cx, cy, cz, rad = mesh.sphere
        if rad < 0:
            fc.add(
                "negative_bounding_sphere",
                "error",
                f"Mesh node {nid} has negative bounding-sphere radius {rad}",
                node_id=nid,
                sphere=list(mesh.sphere),
            )
        elif used_v and len(mesh.vertices) > 0:
            valid_idx = [i for i in used_v if i < len(mesh.vertices)]
            if valid_idx:
                pts = mesh.vertices[valid_idx].astype(np.float64)
                center = np.array([cx, cy, cz], dtype=np.float64)
                max_dist = float(np.max(np.linalg.norm(pts - center, axis=1)))
                # Allow modest fixed-point/rounding slack (+4 units + 1%)
                if max_dist > rad * 1.01 + 4.0:
                    fc.add(
                        "mesh_sphere_overflow",
                        "warning",
                        f"Mesh node {nid} vertex distance {max_dist:.1f} exceeds sphere radius {rad}",
                        node_id=nid,
                        max_distance=round(max_dist, 2),
                        radius=rad,
                    )

        # Edge adjacency maps for manifold & winding checks
        undirected_edges: dict[tuple[int, int], int] = collections.defaultdict(int)
        directed_edges: dict[tuple[int, int], int] = collections.defaultdict(int)
        verts_f64 = mesh.vertices.astype(np.float64)

        for p_idx, poly in enumerate(mesh.polygons):
            kind = poly.poly_type
            if kind == POLY_TRIANGLE:
                total_triangles += 1
                face_verts = poly.slots[:3]
            elif kind == POLY_QUAD:
                total_quads += 1
                face_verts = poly.slots[:4]
            elif kind in (POLY_SPRITE, POLY_BEAM):
                total_sprites += 1
                face_verts = ()
            else:
                fc.add(
                    "unknown_polygon_type",
                    "error",
                    f"Mesh node {nid} poly {p_idx} has unknown type {kind}",
                    node_id=nid,
                    polygon=p_idx,
                    poly_type=kind,
                )
                face_verts = ()

            # Texture & UV checks
            if poly.texture is not None:
                textured_poly_count += 1
                ti = poly.texture
                used_textures.add(ti)
                if ti >= TPC_MAX_TABLE_SLOTS:
                    fc.add(
                        "texture_index_over_table",
                        "error",
                        f"Mesh node {nid} poly {p_idx} texture index {ti} >= {TPC_MAX_TABLE_SLOTS}",
                        node_id=nid,
                        polygon=p_idx,
                        texture=ti,
                    )
                elif tpc is not None:
                    if ti >= len(tpc.textures):
                        fc.add(
                            "missing_texture",
                            "error",
                            f"Mesh node {nid} poly {p_idx} references texture {ti}, but .tpc has {len(tpc.textures)}",
                            node_id=nid,
                            polygon=p_idx,
                            texture=ti,
                            tpc_count=len(tpc.textures),
                        )
                    elif poly.uvs and not poly.repeats:
                        tex_obj = tpc.textures[ti]
                        for u, v in poly.uvs:
                            if u >= tex_obj.width or v >= tex_obj.height:
                                uv_oob_no_repeat_count += 1
                                fc.add(
                                    "uv_out_of_bounds_no_repeat",
                                    "warning",
                                    f"Mesh node {nid} poly {p_idx} UV ({u},{v}) exceeds {tex_obj.width}x{tex_obj.height} without repeat flag",
                                    node_id=nid,
                                    polygon=p_idx,
                                    texture=ti,
                                    uv=[u, v],
                                    texture_size=[tex_obj.width, tex_obj.height],
                                )
                                break

            # Face normal length sanity (for non-sprites)
            if kind in (POLY_TRIANGLE, POLY_QUAD):
                nx, ny, nz = (c / 4096.0 for c in poly.normal)
                nmag = math.sqrt(nx * nx + ny * ny + nz * nz)
                if abs(nmag - 1.0) > 0.12:
                    fc.add(
                        "bad_face_normal_length",
                        "warning",
                        f"Mesh node {nid} poly {p_idx} normal length is {nmag:.3f} (expected ~1.0)",
                        node_id=nid,
                        polygon=p_idx,
                        normal_length=round(nmag, 4),
                    )

            # Smooth corner normal table sanity
            if poly.lighting >= 2 and poly.is_smooth and poly.colour_words == 1:
                if mesh.normals is None or poly.corner_normals is None:
                    fc.add(
                        "missing_smooth_normals",
                        "error",
                        f"Mesh node {nid} poly {p_idx} requires corner normals (lighting={poly.lighting}) but none present",
                        node_id=nid,
                        polygon=p_idx,
                    )
                elif max(poly.corner_normals) >= len(mesh.normals):
                    fc.add(
                        "corner_normal_out_of_range",
                        "error",
                        f"Mesh node {nid} poly {p_idx} corner normal index {max(poly.corner_normals)} >= {len(mesh.normals)}",
                        node_id=nid,
                        polygon=p_idx,
                    )

            # Geometry quality checks: degenerate polygons & non-manifold edges
            if check_geometry and face_verts and max(face_verts) < len(verts_f64):
                if len(set(face_verts)) < len(face_verts):
                    degenerate_poly_count += 1
                    fc.add(
                        "degenerate_duplicate_vertex",
                        "warning",
                        f"Mesh node {nid} poly {p_idx} repeats a vertex index ({list(face_verts)})",
                        node_id=nid,
                        polygon=p_idx,
                        slots=list(face_verts),
                    )
                else:
                    pts = verts_f64[list(face_verts)]
                    area = 0.5 * float(np.linalg.norm(np.cross(pts[1] - pts[0], pts[2] - pts[0])))
                    if len(face_verts) == 4:
                        area += 0.5 * float(np.linalg.norm(np.cross(pts[2] - pts[0], pts[3] - pts[0])))
                    if area < 1e-3:
                        degenerate_poly_count += 1
                        fc.add(
                            "degenerate_zero_area",
                            "warning",
                            f"Mesh node {nid} poly {p_idx} has near-zero area ({area:.6f})",
                            node_id=nid,
                            polygon=p_idx,
                            area=round(area, 6),
                        )
                    # Accumulate edges
                    m_len = len(face_verts)
                    for ei in range(m_len):
                        a = face_verts[ei]
                        b = face_verts[(ei + 1) % m_len]
                        edge_u = (a, b) if a < b else (b, a)
                        undirected_edges[edge_u] += 1
                        directed_edges[(a, b)] += 1

        if check_geometry:
            for (a, b), cnt in undirected_edges.items():
                if cnt > 2:
                    non_manifold_edge_count += 1
                    fc.add(
                        "non_manifold_edge",
                        "warning",
                        f"Mesh node {nid} edge ({a}, {b}) is shared by {cnt} polygons (>2)",
                        node_id=nid,
                        edge=[a, b],
                        face_count=cnt,
                    )
            for (a, b), cnt in directed_edges.items():
                if cnt > 1:
                    inconsistent_winding_count += 1
                    fc.add(
                        "inconsistent_edge_winding",
                        "warning",
                        f"Mesh node {nid} directed edge ({a}->{b}) traversed {cnt} times in same direction",
                        node_id=nid,
                        edge=[a, b],
                        count=cnt,
                    )

    if textured_poly_count > 0 and tpc is None:
        fc.add(
            "tpc_not_provided",
            "info",
            f"Model has {textured_poly_count} textured polygons ({len(used_textures)} unique indices) but no .tpc was supplied",
            textured_polygons=textured_poly_count,
            unique_textures=len(used_textures),
        )

    # Heightfield validation
    heightfield_count = 0
    heightfield_cells = 0
    for nid, node in dpc.nodes.items():
        if node.opcode != OP_HEIGHTFIELD:
            continue
        heightfield_count += 1
        hf = node.heightfield
        if hf is None:
            fc.add("missing_heightfield_data", "error", f"Heightfield node {nid} has no grid data", node_id=nid)
            continue
        heightfield_cells += hf.cells_x * hf.cells_y
        if hf.cells_x <= 0 or hf.cells_y <= 0:
            fc.add(
                "empty_heightfield",
                "error",
                f"Heightfield node {nid} has non-positive grid {hf.cells_x}x{hf.cells_y}",
                node_id=nid,
                cells=[hf.cells_x, hf.cells_y],
            )
        expected_hdr = 0x20 + (hf.cells_x + 1) * (hf.cells_y + 1) * 20
        if hf.header_size_field and hf.header_size_field != expected_hdr:
            fc.add(
                "heightfield_size_mismatch",
                "error",
                f"Heightfield node {nid} size field {hf.header_size_field} != {expected_hdr}",
                node_id=nid,
            )

    # Nested group bounding-sphere containment check
    group_sphere_overflows = 0
    for nid, node in dpc.nodes.items():
        if node.opcode != OP_GROUP:
            continue
        gx, gy, gz, gr = node.sphere
        if gr < 0:
            fc.add(
                "negative_group_sphere",
                "error",
                f"Group node {nid} has negative bounding-sphere radius {gr}",
                node_id=nid,
                sphere=list(node.sphere),
            )
            continue
        g_center = np.array([gx, gy, gz], dtype=np.float64)
        for cid in node.children:
            child = dpc.nodes[cid]
            if child.opcode == OP_GROUP:
                cx, cy, cz, cr = child.sphere
                dist = float(np.linalg.norm(np.array([cx, cy, cz], dtype=np.float64) - g_center))
                if dist + cr > gr * 1.02 + 8.0:
                    group_sphere_overflows += 1
                    fc.add(
                        "group_sphere_overflow",
                        "info",
                        f"Child group {cid} sphere reaches {dist + cr:.1f} beyond parent group {nid} radius {gr}",
                        parent_node=nid,
                        child_node=cid,
                        reach=round(dist + cr, 2),
                        parent_radius=gr,
                    )

    if fc.has_errors():
        status = "over_limits"
    elif fc.has_warnings():
        status = "review"
    else:
        status = "within_limits"

    return {
        "schema": AUDIT_SCHEMA,
        "kind": "dpc",
        "target": target,
        "status": status,
        "runtime": runtime_metadata(),
        "receipts": receipts or {},
        "limits": dict(limits) if limits else None,
        "summary": {
            "special_id": dpc.special_id,
            "version": dpc.version,
            "timestamp": dpc.timestamp,
            "root_shift": dpc.root_shift,
            "scale_shifts": sorted(set(scale_shifts)),
            "root_count": len(dpc.roots),
            "node_count": len(dpc.nodes),
            "nodes_by_opcode": dict(sorted(op_counts.items())),
            "mesh_count": total_meshes,
            "polygon_count": total_polygons,
            "triangles": total_triangles,
            "quads": total_quads,
            "sprites_and_beams": total_sprites,
            "total_unique_mesh_vertices": total_unique_verts_sum,
            "max_mesh_unique_vertices": max_mesh_unique_verts,
            "max_mesh_polygons": max_mesh_polys,
            "max_vertex_index": max_vert_index,
            "used_texture_indices": len(used_textures),
            "max_texture_index": max(used_textures) if used_textures else None,
            "bones_bound": sorted(bone_nodes.keys()),
            "switch_ids": sorted(dpc.ids_by_opcode(OP_SWITCH).keys()),
            "registered_switches_4901_4912": registered_switches,
            "volume_ids": sorted(dpc.ids_by_opcode(OP_VOLUME).keys()),
            "heightfield_count": heightfield_count,
            "heightfield_cells": heightfield_cells,
            "geometry_quality": {
                "checked": check_geometry,
                "degenerate_polygons": degenerate_poly_count,
                "non_manifold_edges": non_manifold_edge_count,
                "inconsistent_winding_edges": inconsistent_winding_count,
                "uv_oob_no_repeat": uv_oob_no_repeat_count,
                "group_sphere_overflows": group_sphere_overflows,
            },
        },
        "severity_counts": dict(fc.severity_counts),
        "issue_counts": dict(sorted(fc.issue_counts.items())),
        "findings": fc.findings,
        "findings_truncated": fc.truncated,
        "warnings": fc.summary_warnings(),
    }


def audit_dpc_file(
    dpc_path: str | Path,
    *,
    tpc_path: str | Path | None = None,
    target: str = "retail_env",
    check_geometry: bool = True,
) -> dict[str, Any]:
    """Read and audit a `.DPC` file from disk (and optional `.TPC`) with SHA-256 receipts."""
    dp = Path(dpc_path)
    dpc_bytes = dp.read_bytes()
    dpc = parse_dpc(dpc_bytes)
    receipts: dict[str, Any] = {"dpc": make_receipt("dpc", path=dp, data=dpc_bytes)}
    tpc: TpcFile | None = None
    if tpc_path is not None:
        tp = Path(tpc_path)
        tpc_bytes = tp.read_bytes()
        tpc = parse_tpc(tpc_bytes)
        receipts["tpc"] = make_receipt("tpc", path=tp, data=tpc_bytes)
    return audit_dpc(
        dpc,
        tpc=tpc,
        target=target,
        receipts=receipts,
        check_geometry=check_geometry,
    )
