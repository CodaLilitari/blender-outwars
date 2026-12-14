# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic tests for standalone Python/NumPy DPC, TPC, and Motion audits."""
from __future__ import annotations

import unittest

import numpy as np

from blender_outwars.audits import (
    AUDIT_SCHEMA,
    audit_dpc,
    audit_motion,
    audit_tpc,
    make_receipt,
)
from blender_outwars.core import (
    CMD_QUAD,
    CMD_TEXTURED,
    DpcFile,
    DpcMesh,
    DpcNode,
    DpcPolygon,
    FLAG_8BPP,
    FLAG_OWN_PALETTE,
    FLAG_SEE_THROUGH,
    MC_VECTORS,
    MotionFile,
    OP_GROUP,
    OP_MESH,
    OP_SWITCH,
    OP_TRANSFORM,
    POLY_QUAD,
    POLY_TRIANGLE,
    TpcFile,
    TpcTexture,
    build_simple_mesh_dpc,
    write_dpc,
)
from tests.test_core_formats import make_synthetic_motion, make_synthetic_rigged_dpc, make_synthetic_tpc


class TestStandaloneAudits(unittest.TestCase):
    def test_clean_cube_dpc_and_tpc_within_limits(self) -> None:
        verts = [
            (-16, -16, -16), (16, -16, -16), (16, 16, -16), (-16, 16, -16),
            (-16, -16, 16), (16, -16, 16), (16, 16, 16), (-16, 16, 16),
        ]
        # Consistent CCW manifold cube faces
        faces = [
            (0, 3, 2, 1),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (2, 3, 7, 6),
            (0, 4, 7, 3),
            (1, 2, 6, 5),
        ]
        uvs = [[(0, 0), (15, 0), (15, 15), (0, 15)] for _ in faces]
        dpc = build_simple_mesh_dpc(
            verts, faces, special_id=1020, texture_index=0, uvs_per_face=uvs, timestamp=888000000
        )
        tpc = make_synthetic_tpc(timestamp=888000000)

        rep = audit_dpc(
            dpc, tpc=tpc, target="retail_unit", receipts={"dpc": make_receipt("dpc", data=write_dpc(dpc))}
        )
        self.assertEqual(rep["schema"], AUDIT_SCHEMA)
        self.assertEqual(rep["status"], "within_limits")
        self.assertEqual(rep["severity_counts"]["error"], 0)
        self.assertEqual(rep["severity_counts"]["warning"], 0)
        self.assertEqual(len(rep["receipts"]["dpc"]["sha256"]), 64)

        trep = audit_tpc(tpc, dpc=dpc)
        self.assertEqual(trep["status"], "within_limits")
        self.assertEqual(trep["summary"]["unused_texture_count"], 1)  # tex 1 unused -> info only

    def test_dpc_audit_catches_errors_and_geometry_defects(self) -> None:
        # Mesh with degenerate triangle, non-manifold edge (3 faces share edge 0-1),
        # missing texture 9, bad bone channel 25, and tiny bounding sphere.
        verts = np.array(
            [
                [0, 0, 0],
                [100, 0, 0],
                [50, 80, 0],
                [50, -80, 0],
                [50, 0, 80],
            ],
            dtype="<i2",
        )
        polys = [
            # Three triangles sharing edge (0, 1) -> non-manifold
            DpcPolygon(POLY_TRIANGLE, (0, 2, 1, 0), (0, 0, 4096), 0x20 | CMD_TEXTURED, uvs=[(0, 0), (50, 0), (0, 50)], texture=0),
            DpcPolygon(POLY_TRIANGLE, (0, 3, 1, 0), (0, 0, -4096), 0x20, texture=None),
            DpcPolygon(POLY_TRIANGLE, (0, 4, 1, 0), (0, 4096, 0), 0x20 | CMD_TEXTURED, uvs=[(0, 0), (4, 0), (0, 4)], texture=9),
            # Degenerate duplicate vertex
            DpcPolygon(POLY_TRIANGLE, (0, 0, 1, 0), (0, 0, 4096), 0x20),
        ]
        mesh = DpcMesh(vertices=verts, polygons=polys, sphere=(0, 0, 0, 5))  # sphere too small
        nodes = {
            0: DpcNode(node_id=0, opcode=OP_GROUP, special_id=100, children=[1], sphere=(0, 0, 0, 5)),
            1: DpcNode(node_id=1, opcode=OP_TRANSFORM, bone=25, children=[2]),  # bone > 18!
            2: DpcNode(node_id=2, opcode=OP_MESH, mesh=mesh),
        }
        dpc = DpcFile(roots=[0], nodes=nodes, timestamp=12345)
        tpc = make_synthetic_tpc(timestamp=99999)  # timestamp mismatch!

        rep = audit_dpc(dpc, tpc=tpc, target="retail_unit")
        self.assertEqual(rep["status"], "over_limits")
        ic = rep["issue_counts"]
        self.assertIn("bone_out_of_range", ic)
        self.assertIn("missing_texture", ic)
        self.assertIn("degenerate_duplicate_vertex", ic)
        self.assertIn("non_manifold_edge", ic)
        self.assertIn("mesh_sphere_overflow", ic)
        self.assertIn("uv_out_of_bounds_no_repeat", ic)
        self.assertIn("tpc_timestamp_mismatch", ic)

    def test_dpc_audit_catches_registered_switch_overflow(self) -> None:
        # 33 switches with special_id 4901 exceed retail's 32-slot switch table
        mesh = DpcMesh(vertices=np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0]], dtype="<i2"), polygons=[], sphere=(0, 0, 0, 16))
        nodes = {0: DpcNode(node_id=0, opcode=OP_GROUP, special_id=1, children=list(range(1, 34)), sphere=(0, 0, 0, 16))}
        nodes[34] = DpcNode(node_id=34, opcode=OP_MESH, mesh=mesh)
        for i in range(1, 34):
            nodes[i] = DpcNode(node_id=i, opcode=OP_SWITCH, special_id=4901, switch_instance=i, children=[34])
        rep = audit_dpc(DpcFile(roots=[0], nodes=nodes), target="retail_env")
        self.assertEqual(rep["status"], "over_limits")
        self.assertIn("too_many_registered_switches", rep["issue_counts"])
        self.assertEqual(rep["summary"]["registered_switches_4901_4912"], 33)

    def test_tpc_audit_catches_bad_see_through_and_npot_and_over_limit(self) -> None:
        pal_no_zero = np.full(256, 0x0421, dtype="<u2")  # no 0x0000!
        t_bad = TpcTexture(
            index=0,
            width=18,  # not power of 2
            height=18,
            flags=FLAG_8BPP | FLAG_OWN_PALETTE | FLAG_SEE_THROUGH,
            palette_owner=0,
            palette=pal_no_zero,
            pixels=np.zeros((18, 18), dtype=np.uint8),
        )
        t_huge = TpcTexture(
            index=1,
            width=600,  # > 512!
            height=64,
            flags=FLAG_8BPP,
            palette_owner=0,
            palette=None,
            pixels=np.zeros((64, 600), dtype=np.uint8),
        )
        rep = audit_tpc(TpcFile(textures=[t_bad, t_huge]))
        self.assertEqual(rep["status"], "over_limits")
        self.assertIn("see_through_missing_key", rep["issue_counts"])
        self.assertIn("non_power_of_two", rep["issue_counts"])
        self.assertIn("dimension_over_limit", rep["issue_counts"])

    def test_motion_audit_clean_and_pop_and_binding(self) -> None:
        dpc = make_synthetic_rigged_dpc()
        motion = make_synthetic_motion(8)
        clean = audit_motion(motion, dpc=dpc)
        self.assertEqual(clean["status"], "consistent")
        self.assertEqual(clean["summary"]["binding"]["skeleton_bones"], [1, 2])

        # Inject an angle pop (180 deg = 2048 steps), a root jump, and an unmapped channel (ch 7)
        bad_frames = motion.frames.copy()
        bad_frames[3, 1, 0] = 2047
        bad_frames[4, 0] = (1000, 600, 0)
        bad_frames[2, 7] = (500, 0, 0)
        bad_motion = MotionFile(frames=bad_frames, extra_bytes=b"\x00" * 16, source_name="bad.mc")
        bad_rep = audit_motion(bad_motion, dpc=dpc, check_loop_seam=True)
        self.assertEqual(bad_rep["status"], "review")
        ic = bad_rep["issue_counts"]
        self.assertIn("angle_pop", ic)
        self.assertIn("root_jump", ic)
        self.assertIn("unmapped_active_channel", ic)
        self.assertIn("trailing_extra_bytes", ic)

    def test_audits_cli_module_execution(self) -> None:
        import json
        import os
        from pathlib import Path
        import subprocess
        import sys
        import tempfile

        dpc = make_synthetic_rigged_dpc()
        tpc = make_synthetic_tpc()
        with tempfile.TemporaryDirectory() as td:
            dp = Path(td) / "unit.dpc"
            tp = Path(td) / "unit.tpc"
            dp.write_bytes(write_dpc(dpc))
            from blender_outwars.core import write_tpc

            tp.write_bytes(write_tpc(tpc))
            env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "blender_outwars.audits", "dpc", str(dp), "--tpc", str(tp), "--target", "retail_unit"],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            doc = json.loads(proc.stdout)
            self.assertEqual(doc["schema"], AUDIT_SCHEMA)
            self.assertEqual(doc["severity_counts"]["error"], 0)


if __name__ == "__main__":
    unittest.main()
