# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the deterministic Blender 4.2+ extension packager (`tools/build_extension.py`)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import tomllib
import unittest
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_builder():
    script = REPO_ROOT / "tools" / "build_extension.py"
    spec = importlib.util.spec_from_file_location("test_build_ext_mod", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestBuildExtension(unittest.TestCase):
    def test_deterministic_build_and_validation_and_unpacked_import(self) -> None:
        builder = _load_builder()
        with tempfile.TemporaryDirectory() as td:
            out1 = Path(td) / "dist1"
            out2 = Path(td) / "dist2"
            zip1, rec1 = builder.build_extension(REPO_ROOT, out1)
            zip2, rec2 = builder.build_extension(REPO_ROOT, out2)

            self.assertTrue(zip1.is_file())
            self.assertTrue(rec1.is_file())
            sha1 = hashlib.sha256(zip1.read_bytes()).hexdigest()
            sha2 = hashlib.sha256(zip2.read_bytes()).hexdigest()
            self.assertEqual(sha1, sha2, "Deterministic packaging must yield identical SHA-256")

            receipt = json.loads(rec1.read_text(encoding="utf-8"))
            self.assertEqual(receipt["archive"]["sha256"], sha1)
            self.assertEqual(receipt["extension_id"], "blender_outwars")

            val = builder.validate_extension_zip(zip1)
            self.assertTrue(val["valid"], f"Validation failed: {val['errors']}")
            self.assertEqual(val["manifest"]["id"], "blender_outwars")
            self.assertGreaterEqual(val["archive"]["python_files"], 10)

            # Verify the unpacked extension works inside a Blender-like `bl_ext.user_default.blender_outwars` package!
            unpack_root = Path(td) / "bl_ext_root"
            ext_dir = unpack_root / "bl_ext" / "user_default" / "blender_outwars"
            ext_dir.mkdir(parents=True)
            with zipfile.ZipFile(zip1, "r") as zf:
                zf.extractall(ext_dir)

            sys.path.insert(0, str(unpack_root))
            try:
                import importlib

                mod = importlib.import_module("bl_ext.user_default.blender_outwars")
                self.assertTrue(hasattr(mod, "register"))
                self.assertTrue(hasattr(mod, "unregister"))
                core_mod = importlib.import_module("bl_ext.user_default.blender_outwars.core")
                self.assertIn("active_backend", core_mod.backend_info())
                aud_mod = importlib.import_module("bl_ext.user_default.blender_outwars.audits")
                self.assertEqual(aud_mod.AUDIT_SCHEMA, "blender-outwars-audit-v1")
            finally:
                sys.path.remove(str(unpack_root))
                for k in list(sys.modules.keys()):
                    if k == "bl_ext" or k.startswith("bl_ext."):
                        sys.modules.pop(k, None)

    def test_wheels_bundling_for_owformats_slot(self) -> None:
        builder = _load_builder()
        with tempfile.TemporaryDirectory() as td:
            wheels_dir = Path(td) / "wheels"
            wheels_dir.mkdir()
            fake_whl = wheels_dir / "owformats-0.1.0-cp311-abi3-manylinux_2_17_x86_64.whl"
            with zipfile.ZipFile(fake_whl, "w") as wf:
                wf.writestr("owformats/__init__.py", "__version__ = '0.1.0'\n")
            out_dir = Path(td) / "dist_whl"
            arc, rec = builder.build_extension(REPO_ROOT, out_dir, wheels_dir=wheels_dir)
            val = builder.validate_extension_zip(arc)
            self.assertTrue(val["valid"], f"Wheel build validation failed: {val['errors']}")
            self.assertEqual(
                val["manifest"]["wheels_declared"],
                ["./wheels/owformats-0.1.0-cp311-abi3-manylinux_2_17_x86_64.whl"],
            )
            with zipfile.ZipFile(arc, "r") as zf:
                m = tomllib.loads(zf.read("blender_manifest.toml").decode("utf-8"))
                self.assertEqual(len(m["wheels"]), 1)
                self.assertIn("wheels/owformats-0.1.0-cp311-abi3-manylinux_2_17_x86_64.whl", zf.namelist())

    def test_refuses_output_inside_git_checkout(self) -> None:
        builder = _load_builder()
        with self.assertRaises(ValueError):
            builder.build_extension(REPO_ROOT, REPO_ROOT / "dist_forbidden")


if __name__ == "__main__":
    unittest.main()
