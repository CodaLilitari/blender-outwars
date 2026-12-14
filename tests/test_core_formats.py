# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic roundtrip tests for .FF, .TPC, .DPC, .MC, BVH, OBJ, and glTF 2.0."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from blender_outwars.core import (
    CMD_QUAD,
    CMD_SMOOTH,
    CMD_TEXTURED,
    DPC_DEFAULT_BASE,
    DPC_DEFAULT_SHIFT,
    DpcFile,
    DpcHeightfield,
    DpcLodBand,
    DpcMesh,
    DpcNode,
    DpcPolygon,
    FLAG_8BPP,
    FLAG_NO_FILTER,
    FLAG_OWN_PALETTE,
    FLAG_SEE_THROUGH,
    FfArchive,
    MC_VECTORS,
    MotionFile,
    OP_ANIMATION,
    OP_GROUP,
    OP_HEIGHTFIELD,
    OP_LEAF8,
    OP_LOD,
    OP_MESH,
    OP_SCALE,
    OP_SWITCH,
    OP_TRANSFORM,
    OP_TRANSLATION,
    OP_VOLUME,
    OP_ZONE,
    POLY_QUAD,
    POLY_TRIANGLE,
    TpcFile,
    TpcTexture,
    angles_to_rotation_matrix,
    build_gltf_document,
    build_simple_mesh_dpc,
    compute_bounding_sphere,
    encode_rgba_to_tpc_texture,
    evaluate_instances,
    export_bvh,
    export_bvh_text,
    export_gltf,
    export_obj,
    extract_skeleton,
    extract_skeleton_info,
    pack_ff,
    parse_bvh_to_mc,
    parse_dpc,
    parse_mc,
    parse_tpc,
    read_png,
    rotation_matrix_to_fixed_columns,
    write_dpc,
    write_mc,
    write_png,
    write_tpc,
)


def make_synthetic_rigged_dpc() -> DpcFile:
    """Build a synthetic rigged unit .DPC with bone-0 fixer, bone 1 (hip), bone 2 (torso)."""
    verts = np.array(
        [
            [-10, -10, 0],
            [10, -10, 0],
            [10, 10, 0],
            [-10, 10, 0],
            [0, 0, 20],
        ],
        dtype="<i2",
    )
    polys = [
        DpcPolygon(
            poly_type=POLY_QUAD,
            slots=(0, 3, 2, 1),
            normal=(0, 0, -4096),
            command=0x20 | CMD_QUAD | CMD_TEXTURED,
            colour=0xFFFFFF,
            uvs=[(0, 0), (0, 15), (15, 15), (15, 0)],
            texture=0,
        ),
        DpcPolygon(
            poly_type=POLY_TRIANGLE,
            slots=(0, 1, 4, 0),
            normal=(0, -3664, 1832),
            command=0x20 | CMD_TEXTURED,
            colour=0xFFFFFF,
            uvs=[(0, 0), (15, 0), (8, 15)],
            texture=0,
        ),
    ]
    sphere = compute_bounding_sphere(verts)
    mesh = DpcMesh(vertices=verts, polygons=polys, sphere=sphere, special_id=100)
    ident_cols = rotation_matrix_to_fixed_columns(np.eye(3))
    # Fixer converts Y-up -> Z-up: rotation +90 deg about X
    fixer_rot = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    fixer_cols = rotation_matrix_to_fixed_columns(fixer_rot)

    nodes = {
        0: DpcNode(node_id=0, opcode=OP_GROUP, special_id=100, children=[1], sphere=sphere),
        1: DpcNode(
            node_id=1, opcode=OP_TRANSFORM, bone=0, rotation_fixed=fixer_cols, children=[2]
        ),
        2: DpcNode(
            node_id=2, opcode=OP_TRANSFORM, bone=1, rotation_fixed=ident_cols,
            translation=(0, 50, 0), children=[3, 4],
        ),
        3: DpcNode(node_id=3, opcode=OP_MESH, special_id=100, mesh=mesh),
        4: DpcNode(
            node_id=4, opcode=OP_TRANSFORM, bone=2, rotation_fixed=ident_cols,
            translation=(0, 40, 0), children=[5],
        ),
        5: DpcNode(node_id=5, opcode=OP_MESH, special_id=100, mesh=mesh),
    }
    return DpcFile(roots=[0], nodes=nodes, root_shift=DPC_DEFAULT_SHIFT, timestamp=888000000)


def make_synthetic_tpc(timestamp: int = 888000000) -> TpcFile:
    """Build a 2-texture synthetic .TPC: tex 0 with own palette + transparency, tex 1 sharing palette 0."""
    rgba0 = np.zeros((16, 16, 4), dtype=np.uint8)
    rgba0[:, :, 0] = 220
    rgba0[:, :, 1] = 100
    rgba0[:, :, 2] = 40
    rgba0[:, :, 3] = 255
    rgba0[0:4, 0:4, :] = [0, 0, 0, 0]  # transparent corner
    tex0 = encode_rgba_to_tpc_texture(
        rgba0, index=0, flags=FLAG_8BPP | FLAG_OWN_PALETTE | FLAG_SEE_THROUGH | FLAG_NO_FILTER
    )
    tex1 = TpcTexture(
        index=1,
        width=16,
        height=16,
        flags=FLAG_8BPP,  # borrows palette 0
        palette_owner=0,
        palette=None,
        pixels=np.full((16, 16), 1, dtype=np.uint8),
    )
    return TpcFile(textures=[tex0, tex1], timestamp=timestamp)


def make_synthetic_motion(frame_count: int = 8) -> MotionFile:
    frames = np.zeros((frame_count, MC_VECTORS, 3), dtype="<i2")
    for f in range(frame_count):
        frames[f, 0] = (f * 5, 600 + f * 3, -f * 2)
        frames[f, 1] = (f * 32, -f * 16, f * 24)
        frames[f, 2] = (f * 16, f * 32, -f * 8)
    return MotionFile(frames=frames, source_name="synth_walk.mc")


class TestCoreFormats(unittest.TestCase):
    def test_ff_pack_and_read_roundtrip(self) -> None:
        raw = pack_ff({"Zeta.dpc": b"DCPM_zeta", "alpha.tpc": b"TCPM_alpha", "Mid.mc": b"1234"})
        arc = FfArchive.from_bytes(raw, source_name="test.ff")
        # Case-insensitive sorted order
        self.assertEqual(arc.names(), ["alpha.tpc", "Mid.mc", "Zeta.dpc"])
        self.assertTrue(arc.has("ALPHA.TPC"))
        self.assertEqual(arc.read_entry("zeta.dpc"), b"DCPM_zeta")
        with tempfile.TemporaryDirectory() as td:
            out = arc.extract_all(td, pattern="*.tpc")
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0].read_bytes(), b"TCPM_alpha")

    def test_tpc_and_png_roundtrip(self) -> None:
        tpc = make_synthetic_tpc()
        blob = write_tpc(tpc)
        tpc2 = parse_tpc(blob)
        self.assertEqual(len(tpc2.textures), 2)
        self.assertTrue(tpc2.textures[0].owns_palette)
        self.assertFalse(tpc2.textures[1].owns_palette)
        self.assertEqual(tpc2.textures[1].palette_owner, 0)
        self.assertTrue(tpc2.textures[0].is_see_through)
        self.assertTrue(tpc2.textures[0].is_unfiltered)

        rgba0 = tpc2.rgba_array(0)
        self.assertEqual(rgba0.shape, (16, 16, 4))
        self.assertEqual(int(rgba0[0, 0, 3]), 0)
        self.assertEqual(int(rgba0[8, 8, 3]), 255)

        with tempfile.TemporaryDirectory() as td:
            png_path = Path(td) / "t0.png"
            write_png(png_path, rgba0)
            decoded = read_png(png_path)
            np.testing.assert_array_equal(decoded, rgba0)

    def test_dpc_all_opcodes_roundtrip(self) -> None:
        # Exercise every structural opcode including smooth normals, repeat, LOD, switch, zone, scale, heightfield
        verts = np.array([[0, 0, 0], [32, 0, 0], [32, 32, 0], [0, 32, 0]], dtype="<i2")
        norms = np.array([[0, 0, 4096]] * 4, dtype="<i2")
        poly = DpcPolygon(
            poly_type=POLY_QUAD,
            slots=(0, 3, 2, 1),
            normal=(0, 0, 4096),
            command=0x20 | CMD_QUAD | CMD_TEXTURED | CMD_SMOOTH,
            colour=0xD2D2D2,
            lighting=3,
            fog=63,
            sort_bias=-4,
            uvs=[(0, 0), (0, 64), (64, 64), (64, 0)],
            texture=0,
            blend=1,
            repeats=True,
            corner_normals=(0, 1, 2, 3),
        )
        sphere = compute_bounding_sphere(verts)
        mesh = DpcMesh(vertices=verts, polygons=[poly], normals=norms, sphere=sphere, special_id=77)
        hf_cells = np.zeros((4, 1, 10), dtype="<i2")
        hf_cells[:, 0, 2] = 4096
        hf_cells[:, 0, 3] = 1
        hf = DpcHeightfield(
            extent=(128, 128),
            origin=(0, 0, 0),
            cell_shift=(1, 1),
            sub_shift=(0, 0),
            cells_x=2,
            cells_y=2,
            two_layers=False,
            cells=hf_cells,
            header_size_field=0x20 + 3 * 3 * 20,
        )
        nodes = {
            0: DpcNode(node_id=0, opcode=OP_GROUP, special_id=1, children=[1, 6, 7], sphere=(16, 16, 0, 64)),
            1: DpcNode(node_id=1, opcode=OP_SWITCH, special_id=4901, switch_instance=2, switch_state=0, children=[2]),
            2: DpcNode(node_id=2, opcode=OP_LOD, lod_center=(0, 0, 0), lod_bands=[DpcLodBand(0, 10000, 3)], children=[3]),
            3: DpcNode(node_id=3, opcode=OP_SCALE, scale_shift=4, children=[4]),
            4: DpcNode(node_id=4, opcode=OP_TRANSLATION, translation=(10, 20, 30), children=[5]),
            5: DpcNode(node_id=5, opcode=OP_MESH, special_id=77, mesh=mesh),
            6: DpcNode(node_id=6, opcode=OP_HEIGHTFIELD, heightfield=hf, children=[5]),
            7: DpcNode(node_id=7, opcode=OP_ZONE, children=[8, 9], zone_volumes=[b"\x03" + b"\x00" * 0x33]),
            8: DpcNode(node_id=8, opcode=OP_ANIMATION, anim_type=1, anim_frame=0, children=[5]),
            9: DpcNode(node_id=9, opcode=OP_VOLUME, special_id=5711, raw_payload=b"\x0d\x00\x4f\x16" + b"\x00" * 0x60),
        }
        dpc = DpcFile(roots=[0], nodes=nodes, root_shift=5, timestamp=888000000, base=DPC_DEFAULT_BASE)
        blob = write_dpc(dpc)
        dpc2 = parse_dpc(blob)
        self.assertEqual(len(dpc2.nodes), len(dpc.nodes))
        self.assertEqual(dpc2.special_id, 1)
        self.assertEqual(len(dpc2.heightfields()), 1)
        self.assertEqual(dpc2.heightfields()[0].cells_x, 2)

        # Verify polygon fields survived roundtrip
        m2 = dpc2.meshes()[0].mesh
        assert m2 is not None
        p2 = m2.polygons[0]
        self.assertEqual(p2.texture, 0)
        self.assertEqual(p2.blend, 1)
        self.assertTrue(p2.repeats)
        self.assertEqual(p2.fog, 63)
        self.assertEqual(p2.sort_bias, -4)
        self.assertEqual(p2.corner_normals, (0, 1, 2, 3))

    def test_mc_and_bvh_roundtrip(self) -> None:
        dpc = make_synthetic_rigged_dpc()
        bones = extract_skeleton(dpc)
        self.assertEqual([b.bone for b in bones], [1, 2])
        motion = make_synthetic_motion(6)
        raw_mc = write_mc(motion)
        motion2 = parse_mc(raw_mc)
        np.testing.assert_array_equal(motion2.frames, motion.frames)

        # Check sampling interpolation
        mid = motion2.sample_pose(1.0, ticks_per_frame=2.0)
        self.assertIn("angles", mid)
        self.assertIn("root", mid)

        # BVH export -> parse back to MC
        bvh_text = export_bvh_text(motion2, bones)
        self.assertIn("ROOT bone1", bvh_text)
        self.assertIn("JOINT bone2", bvh_text)
        rt = parse_bvh_to_mc(bvh_text)
        self.assertEqual(rt.frame_count, motion2.frame_count)
        for f in range(motion2.frame_count):
            self.assertEqual(rt.root_position(f), motion2.root_position(f))
            for b in (1, 2):
                np.testing.assert_array_equal(rt.frames[f, b], motion2.frames[f, b])

    def test_obj_and_gltf_glb_exports(self) -> None:
        dpc = make_synthetic_rigged_dpc()
        tpc = make_synthetic_tpc()
        motion = make_synthetic_motion(5)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            obj_res = export_obj(dpc, tdp / "unit.obj", tpc=tpc, pose=motion.pose_at_frame(2))
            self.assertGreater(obj_res["faces"], 0)
            self.assertTrue((tdp / "unit.mtl").is_file())
            self.assertTrue((tdp / "unit_t000.png").is_file())

            glb_path = tdp / "unit.glb"
            glb_res = export_gltf(dpc, glb_path, tpc=tpc, motion=motion, source_name="unit.dpc")
            self.assertEqual(glb_res["format"], "glb")
            self.assertEqual(glb_res["animations"], 1)
            self.assertEqual(glb_res["skeleton_bones"], 2)
            glb_raw = glb_path.read_bytes()
            magic, ver, length = struct.unpack_from("<III", glb_raw, 0)
            self.assertEqual(magic, 0x46546C67)
            self.assertEqual(ver, 2)
            self.assertEqual(length, len(glb_raw))
            json_len, json_type = struct.unpack_from("<II", glb_raw, 12)
            self.assertEqual(json_type, 0x4E4F534A)
            doc = json.loads(glb_raw[20 : 20 + json_len].decode("utf-8"))
            self.assertEqual(doc["asset"]["version"], "2.0")
            self.assertEqual(len(doc["animations"]), 1)
            self.assertEqual(len(doc["images"]), 1)

            gltf_path = tdp / "unit.gltf"
            gltf_res = export_gltf(dpc, gltf_path, tpc=tpc, source_name="unit.dpc")
            self.assertEqual(gltf_res["format"], "gltf")
            gltf_doc = json.loads(gltf_path.read_text(encoding="utf-8"))
            self.assertTrue(gltf_doc["buffers"][0]["uri"].startswith("data:application/octet-stream;base64,"))

            bvh_path = tdp / "unit.bvh"
            export_bvh(motion, extract_skeleton(dpc), bvh_path)
            self.assertIn("Frames: 5", bvh_path.read_text(encoding="ascii"))

    def test_gltf_empty_dpc_omits_zero_length_buffer(self) -> None:
        empty_dpc = DpcFile(roots=[0], nodes={0: DpcNode(node_id=0, opcode=OP_GROUP, special_id=1)})
        gltf, bin_bytes, summary = build_gltf_document(empty_dpc)
        self.assertEqual(bin_bytes, b"")
        self.assertEqual(summary["binary_bytes"], 0)
        self.assertNotIn("buffers", gltf)
        self.assertNotIn("bufferViews", gltf)
        self.assertNotIn("accessors", gltf)

    def test_dpc_preserves_aux_ptrs_full_leaf8_volume_and_polygon_extras(self) -> None:
        verts = np.array([[0, 0, 0], [32, 0, 0], [32, 32, 0], [0, 32, 0]], dtype="<i2")
        norms = np.array([[0, 0, 4096]] * 4, dtype="<i2")
        p_rep = DpcPolygon(
            poly_type=POLY_QUAD,
            slots=(0, 3, 2, 1),
            normal=(0, 0, 4096),
            command=0x20 | CMD_QUAD | CMD_TEXTURED,
            colour=0xD2D2D2,
            fog=4,
            sort_bias=2,
            packed14_extra=0x4000,
            uvs=[(0, 0), (0, 64), (64, 64), (64, 0)],
            texture=0,
            repeats=True,
            repeat_window=0xE2000210,
        )
        p_smooth_untex = DpcPolygon(
            poly_type=POLY_TRIANGLE,
            slots=(0, 2, 1, 0),
            normal=(0, 0, 4096),
            command=0x20 | CMD_SMOOTH,
            colour=0x808080,
            lighting=3,
            packed14_extra=0x2000,
            corner_normals=(0, 1, 2),
        )
        mesh = DpcMesh(
            vertices=verts,
            polygons=[p_rep, p_smooth_untex],
            normals=norms,
            sphere=(16, 16, 0, 32),
            header_extra=0xCAFEBABE,
        )
        leaf8_hi = bytes([OP_LEAF8, 0, 0, 0, 6]) + bytes(range(1, 0x70 - 4))
        vol_7c = bytes([OP_VOLUME, 0, 0x4F, 0x16]) + bytes((i & 0xFF) for i in range(0x7C - 4))
        anim_hdr = bytes((i + 1) & 0xFF for i in range(28))
        nodes = {
            0: DpcNode(node_id=0, opcode=OP_GROUP, special_id=1, children=[1, 2, 3, 4], sphere=(0, 0, 0, 64)),
            1: DpcNode(node_id=1, opcode=OP_ANIMATION, anim_type=2, anim_frame=0, anim_raw_header=anim_hdr, aux_node_id=5, children=[5]),
            2: DpcNode(node_id=2, opcode=OP_SWITCH, special_id=4901, switch_instance=1, switch_extra=0x11223344, aux_node_id=5, children=[5]),
            3: DpcNode(node_id=3, opcode=OP_LEAF8, raw_payload=leaf8_hi),
            4: DpcNode(node_id=4, opcode=OP_VOLUME, special_id=5711, raw_payload=vol_7c, aux_node_id=5),
            5: DpcNode(node_id=5, opcode=OP_MESH, mesh=mesh),
        }
        dpc = DpcFile(roots=[0], nodes=nodes, root_shift=5, timestamp=888000000)
        blob = write_dpc(dpc)
        dpc2 = parse_dpc(blob)

        self.assertEqual(dpc2.nodes[1].aux_node_id, 5)
        self.assertEqual(dpc2.nodes[2].aux_node_id, 5)
        self.assertEqual(dpc2.nodes[2].switch_extra, 0x11223344)
        self.assertEqual(dpc2.nodes[4].aux_node_id, 5)
        self.assertEqual(len(dpc2.nodes[3].raw_payload), 0x70)
        self.assertEqual(len(dpc2.nodes[4].raw_payload), 0x7C)
        m2 = dpc2.nodes[5].mesh
        assert m2 is not None
        self.assertEqual(m2.header_extra, 0xCAFEBABE)
        self.assertEqual(m2.polygons[0].repeat_window, 0xE2000210)
        self.assertEqual(m2.polygons[0].packed14_extra, 0x4000)
        self.assertEqual(m2.polygons[1].packed14_extra, 0x2000)
        # Verify untextured smooth polygon b12 upper 2 bits == 2 (0x80)
        from blender_outwars.core.dpc import _encode_polygon

        enc_untex_smooth = _encode_polygon(p_smooth_untex)
        self.assertEqual(enc_untex_smooth[0x12] >> 6, 2)

    def test_extract_skeleton_skips_unrelated_bone0_and_captures_scale(self) -> None:
        # Place an unrelated bone-0 transform BEFORE the scaled skeleton fixer!
        base_dpc = make_synthetic_rigged_dpc()
        ident_cols = rotation_matrix_to_fixed_columns(np.eye(3))
        nodes = dict(base_dpc.nodes)
        # Re-parent original root's child (nid 1) under OP_SCALE(shift=8) -> scale 0.125
        nodes[10] = DpcNode(node_id=10, opcode=OP_TRANSFORM, bone=0, rotation_fixed=ident_cols, children=[])
        nodes[11] = DpcNode(node_id=11, opcode=OP_SCALE, scale_shift=8, children=[1])
        nodes[0] = DpcNode(node_id=0, opcode=OP_GROUP, special_id=100, children=[10, 11])
        scaled_dpc = DpcFile(roots=[0], nodes=nodes, root_shift=5)

        info = extract_skeleton_info(scaled_dpc)
        assert info is not None
        self.assertEqual(info.fixer_node_id, 1)
        self.assertAlmostEqual(info.fixer_scale, 0.125, places=6)
        self.assertEqual([b.bone for b in info.bones], [1, 2])

        # Verify glTF binds rigid meshes directly onto bone1 and bone2 with OW_SkeletonFixer scale 0.125
        gltf, _buf, summary = build_gltf_document(
            scaled_dpc, tpc=make_synthetic_tpc(), motion=make_synthetic_motion(4)
        )
        self.assertEqual(summary["bound_bone_meshes"], 2)
        fixer_node = next(n for n in gltf["nodes"] if n["name"] == "OW_SkeletonFixer")
        self.assertAlmostEqual(fixer_node["scale"][0], 0.125, places=6)


if __name__ == "__main__":
    unittest.main()
