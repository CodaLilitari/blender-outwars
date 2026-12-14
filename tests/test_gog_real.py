# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only integration tests against real Outwars GOG 1.0 assets (never modified or committed)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

from blender_outwars.audits import audit_dpc, audit_dpc_file, audit_motion, audit_tpc, audit_tpc_file
from blender_outwars.core import (
    FfArchive,
    build_gltf_document,
    evaluate_instances,
    export_bvh,
    export_gltf,
    extract_skeleton,
    parse_bvh_to_mc,
    parse_dpc,
    parse_mc,
    parse_tpc,
    write_dpc,
    write_tpc,
)
from tests.test_mcp_server import _McpStdioClient

DEFAULT_GOG_DIR = Path("/mnt/c/Users/Andrei/OpenOutwars-work/outwars-gog")
GOG_DIR = Path(os.environ.get("OW_TEST_GAME_DIR", str(DEFAULT_GOG_DIR)))
HAS_GOG = (GOG_DIR / "structs" / "mik01.dpc").is_file() and (GOG_DIR / "units.ff").is_file()
BUILD_OUT = Path("/root/openoutwars-build/blender-outwars/gog-test-out")


@unittest.skipUnless(HAS_GOG, f"Outwars GOG install not found at {GOG_DIR}")
class TestRealGogAssets(unittest.TestCase):
    def test_mik01_dpc_and_tpc_audit_and_rewrite_compat(self) -> None:
        mik_dpc_path = GOG_DIR / "structs" / "mik01.dpc"
        mik_tpc_path = GOG_DIR / "structs" / "mik01.tpc"

        dpc_rep = audit_dpc_file(mik_dpc_path, tpc_path=mik_tpc_path, target="retail_env")
        self.assertEqual(dpc_rep["severity_counts"]["error"], 0)
        self.assertEqual(dpc_rep["summary"]["node_count"], 1112)
        self.assertEqual(dpc_rep["summary"]["mesh_count"], 573)
        self.assertEqual(dpc_rep["summary"]["heightfield_count"], 15)
        self.assertEqual(len(dpc_rep["receipts"]["dpc"]["sha256"]), 64)

        tpc_rep = audit_tpc_file(mik_tpc_path, dpc_path=mik_dpc_path)
        self.assertEqual(tpc_rep["status"], "within_limits")
        self.assertEqual(tpc_rep["summary"]["texture_count"], 184)

        # Rewrite mik01.dpc and verify both blender_outwars AND reference tools/dpc_tool.py parse it
        dpc = parse_dpc(mik_dpc_path.read_bytes())
        rewritten = write_dpc(dpc)
        dpc2 = parse_dpc(rewritten)
        self.assertEqual(len(dpc2.nodes), len(dpc.nodes))
        self.assertEqual(len(dpc2.meshes()), len(dpc.meshes()))
        self.assertEqual(len(dpc2.heightfields()), len(dpc.heightfields()))

        ref_tools = Path("/mnt/c/Users/Andrei/OpenOutwars-work/vespera-repo/tools")
        if (ref_tools / "dpc_tool.py").is_file():
            sys.path.insert(0, str(ref_tools))
            try:
                import dpc_tool  # type: ignore

                ref_parsed = dpc_tool.Dpc(rewritten)
                self.assertEqual(len(ref_parsed.nodes), 1112)
                self.assertEqual(len(ref_parsed.heightfields()), 15)
            finally:
                sys.path.remove(str(ref_tools))

    def test_all_37_gog_structs_dpc_and_tpc_zero_errors(self) -> None:
        structs_dir = GOG_DIR / "structs"
        dpc_files = sorted(structs_dir.glob("*.dpc"))
        self.assertEqual(len(dpc_files), 37)
        for dp in dpc_files:
            tp = dp.with_suffix(".tpc")
            tpc = parse_tpc(tp.read_bytes()) if tp.is_file() else None
            dpc = parse_dpc(dp.read_bytes())
            rep = audit_dpc(dpc, tpc=tpc, target="retail_env", check_geometry=False)
            self.assertEqual(
                rep["severity_counts"]["error"],
                0,
                f"{dp.name} had unexpected errors: {rep['findings']}",
            )
            if tpc is not None:
                trep = audit_tpc(tpc, dpc=dpc)
                self.assertEqual(
                    trep["severity_counts"]["error"],
                    0,
                    f"{tp.name} had unexpected errors: {trep['findings']}",
                )

    def test_units_ff_and_motion_ff_real_audits_and_bvh_gltf(self) -> None:
        u_arc = FfArchive.from_file(GOG_DIR / "units.ff")
        m_arc = FfArchive.from_file(GOG_DIR / "motion.ff")

        unit_dpcs = [e.name for e in u_arc.entries if e.name.lower().endswith(".dpc")]
        self.assertEqual(len(unit_dpcs), 59)
        for name in unit_dpcs:
            dpc = parse_dpc(u_arc.read_entry(name))
            tpc_name = name[:-4] + ".tpc"
            tpc = parse_tpc(u_arc.read_entry(tpc_name)) if u_arc.has(tpc_name) else None
            rep = audit_dpc(dpc, tpc=tpc, target="retail_unit", check_geometry=False)
            self.assertEqual(rep["severity_counts"]["error"], 0, f"units.ff:{name} errors: {rep['findings']}")
            if tpc is not None:
                # Also verify TPC write -> read roundtrip
                tpc_rt = parse_tpc(write_tpc(tpc))
                self.assertEqual(len(tpc_rt.textures), len(tpc.textures))

        # Full geometry + motion binding check on scout_ma.dpc + all 59 motion.ff .mc files
        scout_dpc = parse_dpc(u_arc.read_entry("scout_ma.dpc"))
        scout_tpc = parse_tpc(u_arc.read_entry("scout_ma.tpc"))
        skel = extract_skeleton(scout_dpc)
        self.assertEqual(len(skel), 15)
        self.assertEqual(skel[0].bone, 1)

        mc_names = [e.name for e in m_arc.entries if e.name.lower().endswith(".mc")]
        self.assertEqual(len(mc_names), 59)
        fstand2_seen = False
        for mc_name in mc_names:
            m = parse_mc(m_arc.read_entry(mc_name), source_name=mc_name)
            mrep = audit_motion(m, dpc=scout_dpc)
            self.assertEqual(mrep["severity_counts"]["error"], 0, f"motion.ff:{mc_name} errors: {mrep['findings']}")
            if mc_name.lower() == "fstand2.mc":
                fstand2_seen = True
                self.assertGreater(mrep["summary"]["extra_bytes"], 0)
                self.assertIn("trailing_extra_bytes", mrep["issue_counts"])
        self.assertTrue(fstand2_seen)

        # Export scout_ma.glb (animated) and mwalk1.bvh to external build dir & verify
        BUILD_OUT.mkdir(parents=True, exist_ok=True)
        mwalk1 = parse_mc(m_arc.read_entry("mwalk1.mc"), source_name="mwalk1.mc")
        glb_path = BUILD_OUT / "scout_ma_mwalk1.glb"
        g_res = export_gltf(scout_dpc, glb_path, tpc=scout_tpc, motion=mwalk1, source_name="scout_ma.dpc")
        self.assertEqual(g_res["animations"], 1)
        self.assertEqual(g_res["skeleton_bones"], 15)
        self.assertTrue(glb_path.is_file())

        bvh_path = BUILD_OUT / "mwalk1.bvh"
        export_bvh(mwalk1, skel, bvh_path)
        rt_mc = parse_bvh_to_mc(bvh_path.read_text(encoding="ascii"))
        self.assertEqual(rt_mc.frame_count, mwalk1.frame_count)

    def test_mcp_server_against_real_gog_readonly(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(BUILD_OUT.parent)) as job_td:
            client = _McpStdioClient([GOG_DIR], Path(job_td))
            try:
                client.send("initialize", {"protocolVersion": "2024-11-05"})
                client.send("notifications/initialized", notify=True)

                # Audit mik01.dpc + mik01.tpc over live MCP stdio
                r1 = client.send(
                    "tools/call",
                    {
                        "name": "audit_dpc",
                        "arguments": {
                            "dpc_path": str(GOG_DIR / "structs" / "mik01.dpc"),
                            "tpc_path": str(GOG_DIR / "structs" / "mik01.tpc"),
                            "target": "retail_env",
                        },
                    },
                )
                assert r1 is not None
                sc1 = r1["result"]["structuredContent"]
                self.assertEqual(sc1["status"], "passed")
                self.assertEqual(sc1["audit"]["severity_counts"]["error"], 0)
                self.assertEqual(sc1["audit"]["summary"]["node_count"], 1112)

                # Inspect motion.ff archive list AND mwalk1.mc entry
                r2 = client.send(
                    "tools/call",
                    {"name": "inspect_motion", "arguments": {"motion_path": str(GOG_DIR / "motion.ff")}},
                )
                assert r2 is not None
                self.assertEqual(r2["result"]["structuredContent"]["entry_count"], 60)

                # Export scout_ma.dpc + scout_ma.tpc + mwalk1.mc directly from units.ff & motion.ff to GLB!
                r3 = client.send(
                    "tools/call",
                    {
                        "name": "export_gltf",
                        "arguments": {
                            "dpc_path": str(GOG_DIR / "units.ff"),
                            "entry_name": "scout_ma.dpc",
                            "tpc_path": str(GOG_DIR / "units.ff"),
                            "tpc_entry": "scout_ma.tpc",
                            "motion_path": str(GOG_DIR / "motion.ff"),
                            "motion_entry": "mwalk1.mc",
                            "format": "glb",
                        },
                    },
                )
                assert r3 is not None
                sc3 = r3["result"]["structuredContent"]
                self.assertEqual(sc3["status"], "passed")
                self.assertEqual(sc3["export"]["skeleton_bones"], 15)
                out_glb = Path(sc3["outputs"][0]["path"])
                self.assertEqual(
                    hashlib.sha256(out_glb.read_bytes()).hexdigest(),
                    sc3["outputs"][0]["sha256"],
                )
            finally:
                self.assertEqual(client.close(), 0)

    def test_scout_ma_glb_bone_alignment_and_animated_pose(self) -> None:
        u_arc = FfArchive.from_file(GOG_DIR / "units.ff")
        m_arc = FfArchive.from_file(GOG_DIR / "motion.ff")
        d_scout = parse_dpc(u_arc.read_entry("scout_ma.dpc"))
        t_scout = parse_tpc(u_arc.read_entry("scout_ma.tpc"))
        m_walk = parse_mc(m_arc.read_entry("mwalk1.mc"), source_name="mwalk1.mc")

        gltf, bin_bytes, summary = build_gltf_document(
            d_scout, tpc=t_scout, motion=m_walk, unit_scale=1.0 / 32.0, source_name="scout_ma.dpc"
        )
        self.assertEqual(summary["skeleton_bones"], 15)
        self.assertEqual(summary["bound_bone_meshes"], 13)

        def q2m(q):
            x, y, z, w = q
            return np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                ],
                dtype=np.float64,
            )

        def eval_world(overrides=None):
            overrides = overrides or {}
            nodes = gltf["nodes"]
            world = {}

            def dfs(ni, pm):
                n = nodes[ni]
                ot, orot = overrides.get(ni, (None, None))
                t = np.array(ot if ot is not None else n.get("translation", [0, 0, 0]), dtype=np.float64)
                r = q2m(orot if orot is not None else n.get("rotation", [0, 0, 0, 1]))
                s = np.array(n.get("scale", [1, 1, 1]), dtype=np.float64)
                m4 = np.eye(4, dtype=np.float64)
                m4[:3, :3] = r * s[None, :]
                m4[:3, 3] = t
                w = pm @ m4
                world[ni] = w
                for c in n.get("children", []):
                    dfs(c, w)

            for r in gltf["scenes"][0]["nodes"]:
                dfs(r, np.eye(4))
            return world

        def read_acc(acc_idx):
            acc = gltf["accessors"][acc_idx]
            bv = gltf["bufferViews"][acc["bufferView"]]
            dims = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
            arr = np.frombuffer(bin_bytes, dtype="<f4", count=acc["count"] * dims, offset=bv["byteOffset"])
            return arr.reshape((acc["count"], dims)) if dims > 1 else arr

        node_by_name = {n["name"]: i for i, n in enumerate(gltf["nodes"])}
        fixer_node = gltf["nodes"][node_by_name["OW_SkeletonFixer"]]
        self.assertAlmostEqual(fixer_node["scale"][0], 0.125, places=6)

        # Bind pose: bone18 joint sits right at bone18's mesh centroid (< 0.5 units, vs 24.96 before fix!)
        w_bind = eval_world()
        b18_idx = node_by_name["bone18"]
        b18_pos_local = read_acc(
            gltf["meshes"][gltf["nodes"][b18_idx]["mesh"]]["primitives"][0]["attributes"]["POSITION"]
        )
        b18_world = (w_bind[b18_idx][:3, :3] @ b18_pos_local.T).T + w_bind[b18_idx][:3, 3]
        self.assertLess(float(np.linalg.norm(w_bind[b18_idx][:3, 3] - b18_world.mean(axis=0))), 0.5)

        # Animated frame 8 matches evaluate_instances(pose=frame 8) within 4.12 fixed-point quantum (< 2e-3)
        overrides = {}
        for ch in gltf["animations"][0]["channels"]:
            out_arr = read_acc(gltf["animations"][0]["samplers"][ch["sampler"]]["output"])
            ni = ch["target"]["node"]
            prev = overrides.get(ni, (None, None))
            if ch["target"]["path"] == "translation":
                overrides[ni] = (out_arr[8], prev[1])
            elif ch["target"]["path"] == "rotation":
                overrides[ni] = (prev[0], out_arr[8])
        w_f8 = eval_world(overrides)
        gltf_f8 = (w_f8[b18_idx][:3, :3] @ b18_pos_local.T).T + w_f8[b18_idx][:3, 3]

        zup_to_yup = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)
        ref_pts = []
        for inst in evaluate_instances(d_scout, pose=m_walk.pose_at_frame(8)):
            if inst.bone_ancestors and inst.bone_ancestors[-1] == 18:
                rot = zup_to_yup @ inst.rotation
                move = zup_to_yup @ (inst.translation / 32.0)
                sc = inst.scale / 32.0
                for _p, corners, _u, _n in inst.mesh.iter_faces_ccw():
                    for c in corners:
                        ref_pts.append(sc * (rot @ np.array(c)) + move)
        self.assertLess(float(np.max(np.linalg.norm(gltf_f8 - np.array(ref_pts), axis=1))), 2e-3)

    def test_ow_dpc_fixup_on_rewritten_dead01_anub01_rag02_mik01(self) -> None:
        """Simulate `ow_dpc_fixup` (`src/hook/dpc.c`) on rewritten real GOG levels with aux pointers."""
        for name in ("dead01.dpc", "anub01.dpc", "rag02.dpc", "mik01.dpc"):
            orig_bytes = (GOG_DIR / "structs" / name).read_bytes()
            d1 = parse_dpc(orig_bytes)
            rewritten = write_dpc(d1)

            ver, _ts, fbase, _rs, rptr = struct.unpack_from("<5I", rewritten, 4)
            self.assertEqual(ver, 0x43)

            def rel(ptr: int, buf: bytes = rewritten, base: int = fbase) -> int:
                off = (ptr - base) & ~3
                self.assertTrue(0 <= off < len(buf), f"{name}: OOB pointer {ptr:#x} -> {off:#x}")
                return off

            roff = rel(rptr)
            rcnt = struct.unpack_from("<I", rewritten, roff)[0]
            roots = [rel(p) for p in struct.unpack_from(f"<{rcnt}I", rewritten, roff + 4)]
            visited: set[int] = set()
            valid_ops = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15}
            for root in roots:
                stack = [root]
                while stack:
                    o = stack.pop()
                    if o in visited:
                        continue
                    visited.add(o)
                    op = rewritten[o]
                    self.assertIn(op, valid_ops, f"{name}: invalid op {op} at {o:#x}")
                    if op == 0:
                        rel(struct.unpack_from("<I", rewritten, o + 4)[0])
                        rel(struct.unpack_from("<I", rewritten, o + 0xC)[0])
                    elif op == 1:
                        for i in range(rewritten[o + 0x14]):
                            stack.append(rel(struct.unpack_from("<I", rewritten, o + 0x18 + 4 * i)[0]))
                    elif op == 2:
                        for i in range(struct.unpack_from("<I", rewritten, o + 0x10)[0]):
                            rec = rel(struct.unpack_from("<I", rewritten, o + 0x14 + 4 * i)[0])
                            stack.append(rel(struct.unpack_from("<I", rewritten, rec + 8)[0]))
                    elif op == 3:
                        for i in range(rewritten[o + 0xB]):
                            stack.append(rel(struct.unpack_from("<I", rewritten, o + 0x20 + 4 * i)[0]))
                        p = struct.unpack_from("<I", rewritten, o + 0x1C)[0]
                        if p:
                            self.assertIn(rewritten[rel(p)], valid_ops)
                    elif op == 4:
                        for i in range(rewritten[o + 0x12]):
                            stack.append(rel(struct.unpack_from("<I", rewritten, o + 0x14 + 4 * i)[0]))
                    elif op == 5:
                        for i in range(rewritten[o + 0x36]):
                            stack.append(rel(struct.unpack_from("<I", rewritten, o + 0x38 + 4 * i)[0]))
                    elif op in (7, 8):
                        p = struct.unpack_from("<I", rewritten, o + 0xC)[0]
                        if p:
                            self.assertIn(rewritten[rel(p)], valid_ops)
                    elif op == 9:
                        for i in range(rewritten[o + 6]):
                            stack.append(rel(struct.unpack_from("<I", rewritten, o + 0x10 + 4 * i)[0]))
                        p = struct.unpack_from("<I", rewritten, o + 0xC)[0]
                        if p:
                            self.assertIn(rewritten[rel(p)], valid_ops)
                    elif op == 11:
                        stack.append(rel(struct.unpack_from("<I", rewritten, o + 8)[0]))
                        stack.append(rel(struct.unpack_from("<I", rewritten, o + 0xC)[0]))
                        for i in range(rewritten[o + 6]):
                            rel(struct.unpack_from("<I", rewritten, o + 0x10 + 4 * i)[0])
                    elif op == 12:
                        for i in range(struct.unpack_from("<H", rewritten, o + 6)[0]):
                            stack.append(rel(struct.unpack_from("<I", rewritten, o + 8 + 4 * i)[0]))
                    elif op == 13:
                        p = struct.unpack_from("<I", rewritten, o + 8)[0]
                        if p:
                            self.assertIn(rewritten[rel(p)], valid_ops)
                    elif op == 15:
                        rel(struct.unpack_from("<I", rewritten, o + 4)[0])
                        for i in range(rewritten[o + 0xA]):
                            stack.append(rel(struct.unpack_from("<I", rewritten, o + 0xC + 4 * i)[0]))

            self.assertEqual(len(visited), len(d1.nodes), f"{name}: fixup visited count mismatch")
            d2 = parse_dpc(rewritten)
            for nid in d1.nodes:
                n1, n2 = d1.nodes[nid], d2.nodes[nid]
                self.assertEqual(n1.opcode, n2.opcode)
                self.assertEqual(n1.aux_node_id, n2.aux_node_id)
                if n1.opcode == 13:
                    self.assertEqual(len(n2.raw_payload), 0x7C)
                elif n1.opcode == 8:
                    self.assertEqual(len(n2.raw_payload), len(n1.raw_payload))
                    self.assertIn(len(n2.raw_payload), (0x40, 0x70))


if __name__ == "__main__":
    unittest.main()
