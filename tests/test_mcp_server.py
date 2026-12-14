# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end JSON-RPC 2.0 / MCP stdio tests for `blender-outwars-mcp`."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from blender_outwars.core import write_dpc, write_mc, write_tpc
from tests.test_core_formats import make_synthetic_motion, make_synthetic_rigged_dpc, make_synthetic_tpc

REPO_ROOT = Path(__file__).resolve().parents[1]


class _McpStdioClient:
    """Line-delimited JSON-RPC 2.0 stdio client for testing `blender-outwars-mcp`."""

    def __init__(self, allowed_roots: list[Path], job_root: Path) -> None:
        cmd = [sys.executable, "-B", "-m", "blender_outwars.mcp_server", "--job-root", str(job_root)]
        for r in allowed_roots:
            cmd.extend(["--allow-root", str(r)])
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        self._req_id = 0

    def send(self, method: str, params: dict | None = None, *, notify: bool = False) -> dict | None:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        msg: dict = {"jsonrpc": "2.0", "method": method}
        if not notify:
            self._req_id += 1
            msg["id"] = self._req_id
        if params is not None:
            msg["params"] = params
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        if notify:
            return None
        line = self.proc.stdout.readline()
        if not line:
            stderr = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"MCP server closed stdout unexpectedly; stderr={stderr!r}")
        return json.loads(line)

    def send_content_length(self, method: str, params: dict | None = None) -> dict:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self._req_id += 1
        msg: dict = {"jsonrpc": "2.0", "id": self._req_id, "method": method}
        if params is not None:
            msg["params"] = params
        raw_bytes = json.dumps(msg, ensure_ascii=False).encode("utf-8")
        frame = f"Content-Length: {len(raw_bytes)}\r\n\r\n".encode("ascii") + raw_bytes
        self.proc.stdin.buffer.write(frame)
        self.proc.stdin.buffer.flush()
        hdr = self.proc.stdout.buffer.readline().decode("ascii")
        if not hdr.lower().startswith("content-length:"):
            raise RuntimeError(f"Expected Content-Length header, got {hdr!r}")
        length = int(hdr.split(":", 1)[1].strip())
        _blank = self.proc.stdout.buffer.readline()
        body = self.proc.stdout.buffer.read(length).decode("utf-8")
        return json.loads(body)

    def close(self) -> int:
        if self.proc.stdin:
            self.proc.stdin.close()
        rc = self.proc.wait(timeout=10)
        if self.proc.stdout:
            self.proc.stdout.close()
        if self.proc.stderr:
            self.proc.stderr.close()
        return rc


class TestMcpServerEndToEnd(unittest.TestCase):
    def test_mcp_stdio_lifecycle_tools_and_sandbox(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            allowed = tdp / "allowed"
            outside = tdp / "outside"
            jobs = tdp / "jobs"
            allowed.mkdir()
            outside.mkdir()
            jobs.mkdir()

            dpc_path = allowed / "unit.dpc"
            tpc_path = allowed / "unit.tpc"
            mc_path = allowed / "walk.mc"
            dpc_bytes = write_dpc(make_synthetic_rigged_dpc())
            tpc_bytes = write_tpc(make_synthetic_tpc())
            mc_bytes = write_mc(make_synthetic_motion(6))
            dpc_path.write_bytes(dpc_bytes)
            tpc_path.write_bytes(tpc_bytes)
            mc_path.write_bytes(mc_bytes)

            outside_dpc = outside / "secret.dpc"
            outside_dpc.write_bytes(dpc_bytes)
            symlink_dpc = allowed / "link_secret.dpc"
            symlink_dpc.symlink_to(outside_dpc)

            # Also build a real extension ZIP into allowed/ to test validate_package on ZIP
            builder_script = REPO_ROOT / "tools" / "build_extension.py"
            spec = importlib.util.spec_from_file_location("_mcp_test_builder", builder_script)
            assert spec is not None and spec.loader is not None
            builder = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(builder)
            ext_zip, _ext_rec = builder.build_extension(REPO_ROOT, allowed / "ext_out")

            client = _McpStdioClient([allowed], jobs)
            try:
                # 1. initialize + notifications/initialized + ping
                init = client.send(
                    "initialize",
                    {"protocolVersion": "2024-11-05", "clientInfo": {"name": "unittest", "version": "1.0"}},
                )
                assert init is not None
                self.assertEqual(init["result"]["serverInfo"]["name"], "blender-outwars-mcp")
                self.assertIn("tools", init["result"]["capabilities"])

                client.send("notifications/initialized", notify=True)

                ping = client.send("ping")
                assert ping is not None
                self.assertEqual(ping["result"], {})

                # 2. tools/list + Draft 2020-12 schema checks
                tlist = client.send("tools/list")
                assert tlist is not None
                tools = tlist["result"]["tools"]
                names = {t["name"] for t in tools}
                expected_tools = {
                    "server_info",
                    "inspect_dpc",
                    "audit_dpc",
                    "audit_tpc",
                    "inspect_motion",
                    "audit_motion",
                    "export_obj",
                    "export_gltf",
                    "export_bvh",
                    "validate_package",
                }
                self.assertEqual(names, expected_tools)
                for t in tools:
                    self.assertEqual(t["inputSchema"]["$schema"], "https://json-schema.org/draft/2020-12/schema")

                # 3. server_info
                si = client.send("tools/call", {"name": "server_info", "arguments": {}})
                assert si is not None
                self.assertFalse(si["result"]["isError"])
                self.assertEqual(si["result"]["structuredContent"]["status"], "passed")

                # 4. inspect_dpc
                insp = client.send("tools/call", {"name": "inspect_dpc", "arguments": {"dpc_path": str(dpc_path)}})
                assert insp is not None
                sc = insp["result"]["structuredContent"]
                self.assertEqual(sc["status"], "passed")
                self.assertEqual(sc["inputs"]["dpc"]["sha256"], hashlib.sha256(dpc_bytes).hexdigest())
                self.assertEqual(sc["dpc"]["skeleton_bones"], [1, 2])

                # 5. audit_dpc + report SHA-256 verification
                aud = client.send(
                    "tools/call",
                    {
                        "name": "audit_dpc",
                        "arguments": {
                            "dpc_path": str(dpc_path),
                            "tpc_path": str(tpc_path),
                            "target": "retail_unit",
                        },
                    },
                )
                assert aud is not None
                asc = aud["result"]["structuredContent"]
                self.assertEqual(asc["status"], "passed")
                self.assertEqual(asc["audit"]["severity_counts"]["error"], 0)
                rep_file = Path(asc["report"]["path"])
                self.assertTrue(rep_file.is_file())
                self.assertEqual(
                    hashlib.sha256(rep_file.read_bytes()).hexdigest(),
                    asc["report"]["sha256"],
                )

                # 6. inspect_motion + audit_motion
                im = client.send("tools/call", {"name": "inspect_motion", "arguments": {"motion_path": str(mc_path)}})
                assert im is not None
                self.assertEqual(im["result"]["structuredContent"]["motion"]["frame_count"], 6)

                am = client.send(
                    "tools/call",
                    {"name": "audit_motion", "arguments": {"motion_path": str(mc_path), "dpc_path": str(dpc_path)}},
                )
                assert am is not None
                self.assertEqual(am["result"]["structuredContent"]["audit"]["status"], "consistent")

                # 7. export_gltf (.glb) + verify binary output SHA-256 receipt
                eg = client.send(
                    "tools/call",
                    {
                        "name": "export_gltf",
                        "arguments": {
                            "dpc_path": str(dpc_path),
                            "tpc_path": str(tpc_path),
                            "motion_path": str(mc_path),
                            "format": "glb",
                        },
                    },
                )
                assert eg is not None
                eg_sc = eg["result"]["structuredContent"]
                self.assertEqual(eg_sc["status"], "passed")
                out_glb = Path(eg_sc["outputs"][0]["path"])
                self.assertTrue(out_glb.is_file())
                self.assertEqual(
                    hashlib.sha256(out_glb.read_bytes()).hexdigest(),
                    eg_sc["outputs"][0]["sha256"],
                )

                # 8. export_obj & export_bvh
                eo = client.send(
                    "tools/call",
                    {"name": "export_obj", "arguments": {"dpc_path": str(dpc_path), "tpc_path": str(tpc_path)}},
                )
                assert eo is not None
                self.assertEqual(eo["result"]["structuredContent"]["status"], "passed")
                self.assertGreaterEqual(len(eo["result"]["structuredContent"]["outputs"]), 3)

                eb = client.send(
                    "tools/call",
                    {"name": "export_bvh", "arguments": {"motion_path": str(mc_path), "dpc_path": str(dpc_path)}},
                )
                assert eb is not None
                self.assertEqual(eb["result"]["structuredContent"]["export"]["bones"], 2)

                # 9. validate_package (both extension ZIP and paired asset set)
                vp_zip = client.send(
                    "tools/call",
                    {"name": "validate_package", "arguments": {"extension_zip": str(ext_zip)}},
                )
                assert vp_zip is not None
                self.assertEqual(vp_zip["result"]["structuredContent"]["status"], "passed")
                self.assertTrue(vp_zip["result"]["structuredContent"]["validation"]["valid"])

                vp_pkg = client.send(
                    "tools/call",
                    {
                        "name": "validate_package",
                        "arguments": {
                            "dpc_path": str(dpc_path),
                            "tpc_path": str(tpc_path),
                            "motion_path": str(mc_path),
                            "target": "retail_unit",
                        },
                    },
                )
                assert vp_pkg is not None
                self.assertEqual(vp_pkg["result"]["structuredContent"]["status"], "passed")

                # 10. Path-sandbox enforcement tests
                for bad_path in (
                    str(outside_dpc),                         # outside allowed_roots
                    str(allowed / ".." / "outside" / "secret.dpc"),  # '..' traversal
                    "unit.dpc",                               # relative path
                    str(symlink_dpc),                         # symlink route
                    str(ext_zip),                             # wrong extension for inspect_dpc
                ):
                    bad = client.send("tools/call", {"name": "inspect_dpc", "arguments": {"dpc_path": bad_path}})
                    assert bad is not None
                    self.assertTrue(bad["result"]["isError"], f"Sandbox must reject {bad_path!r}")
                    self.assertEqual(bad["result"]["structuredContent"]["status"], "sandbox_rejected")

                # 11. Content-Length framed request with multi-byte UTF-8 payload (byte-exact, no hang!)
                cl_ping = client.send_content_length("ping")
                self.assertEqual(cl_ping["result"], {})

                cl_utf8 = client.send_content_length(
                    "initialize",
                    {
                        "protocolVersion": "2024-11-05",
                        "clientInfo": {"name": "Outwars — café 日本語 🚀", "version": "1.0"},
                    },
                )
                self.assertEqual(cl_utf8["result"]["serverInfo"]["name"], "blender-outwars-mcp")
            finally:
                rc = client.close()
                self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
