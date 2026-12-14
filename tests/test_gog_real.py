# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only integration tests against real Outwars GOG 1.0 assets (never modified or committed)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest

from blender_outwars.audits import audit_dpc, audit_dpc_file, audit_motion, audit_tpc, audit_tpc_file
from blender_outwars.core import (
    FfArchive,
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


if __name__ == "__main__":
    unittest.main()
