# SPDX-License-Identifier: GPL-3.0-or-later
"""Wheel-safe Blender 4.2+ extension manifest & ZIP archive validator.

Shared by `blender_outwars.mcp_server` (so `validate_package` works even when
`blender-outwars` is installed as a pip wheel without `tools/` adjacent) and
`tools/build_extension.py`.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path
import re
import tomllib
from typing import Any
import zipfile

EXTENSION_ID = "blender_outwars"
SUPPORTED_PLATFORMS = frozenset(
    {
        "linux-x64",
        "linux-arm64",
        "windows-x64",
        "windows-arm64",
        "macos-x64",
        "macos-arm64",
    }
)


def parse_and_validate_manifest(raw_toml: bytes) -> tuple[dict[str, Any], str, str]:
    """Validate `blender_manifest.toml` bytes against the Blender 4.2+ extension spec."""
    manifest = tomllib.loads(raw_toml.decode("utf-8"))
    if manifest.get("schema_version") != "1.0.0":
        raise ValueError("blender_manifest.toml schema_version must be '1.0.0'")
    if manifest.get("id") != EXTENSION_ID:
        raise ValueError(f"blender_manifest.toml id must be {EXTENSION_ID!r}")
    version = manifest.get("version")
    if not isinstance(version, str) or not re.fullmatch(
        r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?", version
    ):
        raise ValueError("blender_manifest.toml version must be valid SemVer")
    if manifest.get("type") != "add-on":
        raise ValueError("blender_manifest.toml type must be 'add-on'")
    bmin = manifest.get("blender_version_min", "")
    parts = (
        [int(x) for x in str(bmin).split(".")[:2]]
        if re.fullmatch(r"\d+\.\d+\.\d+", str(bmin))
        else []
    )
    if len(parts) < 2 or tuple(parts) < (4, 2):
        raise ValueError(f"blender_version_min must be >= 4.2.0 (got {bmin!r})")
    licenses = manifest.get("license", [])
    if "SPDX:GPL-3.0-or-later" not in licenses and "SPDX:GPL-3.0-only" not in licenses:
        raise ValueError("blender_manifest.toml license must include SPDX:GPL-3.0-or-later")

    platforms = manifest.get("platforms", [])
    if platforms:
        if not isinstance(platforms, list) or any(p not in SUPPORTED_PLATFORMS for p in platforms):
            raise ValueError(f"Unsupported platform(s) in manifest: {platforms}")
        platform_tag = platforms[0] if len(platforms) == 1 else "multi"
    else:
        platform_tag = "universal"
    return manifest, version, platform_tag


def validate_extension_zip(zip_path: str | Path) -> dict[str, Any]:
    """Validate a built Blender 4.2+ extension ZIP structure, manifest, and Python syntax."""
    zp = Path(zip_path)
    raw = zp.read_bytes()
    errors: list[str] = []
    warnings: list[str] = []
    manifest_info: dict[str, Any] = {}
    py_count = 0
    wheel_files: list[str] = []

    with zipfile.ZipFile(zp, "r") as zf:
        names = zf.namelist()
        name_set = set(names)
        for req in ("blender_manifest.toml", "LICENSE", "NOTICE", "__init__.py"):
            if req not in name_set:
                errors.append(f"Missing required archive entry: {req}")

        for n in names:
            if n.startswith("/") or ".." in Path(n).parts:
                errors.append(f"Unsafe archive path: {n}")
            if "__pycache__" in Path(n).parts or ".git" in Path(n).parts:
                errors.append(f"Forbidden cache/VCS entry in extension archive: {n}")
            if n.endswith((".pyc", ".pyo", ".dpc", ".tpc", ".ff", ".mc")):
                errors.append(f"Forbidden binary/asset in extension archive: {n}")
            if n.endswith(".whl"):
                wheel_files.append(n)
            if n.endswith(".py"):
                py_count += 1
                try:
                    ast.parse(zf.read(n).decode("utf-8"), filename=n)
                except SyntaxError as exc:
                    errors.append(f"Syntax error in {n}: {exc}")

        if "blender_manifest.toml" in name_set:
            try:
                manifest, version, platform_tag = parse_and_validate_manifest(
                    zf.read("blender_manifest.toml")
                )
                manifest_info = {
                    "id": manifest["id"],
                    "version": version,
                    "blender_version_min": manifest["blender_version_min"],
                    "platform": platform_tag,
                    "wheels_declared": manifest.get("wheels", []),
                }
                for wref in manifest.get("wheels", []):
                    norm = wref.lstrip("./")
                    if norm not in name_set:
                        errors.append(f"Manifest wheel {wref!r} missing from archive")
            except Exception as exc:
                errors.append(f"Invalid blender_manifest.toml: {exc}")

    return {
        "valid": len(errors) == 0,
        "status": "valid" if not errors else "invalid",
        "archive": {
            "path": str(zp),
            "name": zp.name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "size": len(raw),
            "entry_count": len(names),
            "python_files": py_count,
            "bundled_wheels": wheel_files,
        },
        "manifest": manifest_info,
        "errors": errors,
        "warnings": warnings,
    }
