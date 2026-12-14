#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic Blender 4.2+ Extension `.zip` packager and provenance receipt builder.

Modelled on Blender-Sith's `scripts/build_extension.py`:
- Requires `--output-dir` physically outside the source tree AND outside any Git repo.
- Rejects symlinks/junctions in source paths.
- Packages `blender_manifest.toml`, `LICENSE`, `NOTICE`, and `blender_outwars/{__init__,core,audits,addon}`
  at the Blender 4.2+ extension ZIP root (`__init__.py`, `core/...`, `audits/...`, `addon/...`).
- Optionally bundles platform `.whl` wheels (e.g. Apache-2.0 `owformats` PyO3 wheels)
  into `wheels/` and patches `wheels = [...]` in the packaged `blender_manifest.toml`.
- Normalizes text CRLF -> LF, fixes ZIP timestamps to (1980, 1, 1, 0, 0, 0), and writes
  a SHA-256 provenance receipt (`<stem>.receipt.json`) beside the `.zip`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
from typing import Any
import zipfile

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from blender_outwars.core.extension_validator import (
    EXTENSION_ID,
    SUPPORTED_PLATFORMS,
    parse_and_validate_manifest as _parse_and_validate_manifest,
    validate_extension_zip,
)

INCLUDED_SUBPACKAGES = ("core", "audits", "addon")


def _is_link(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def _check_source_root(path: Path) -> Path:
    absolute = Path(os.path.abspath(path))
    for part in (absolute, *absolute.parents):
        if os.path.lexists(part) and _is_link(part):
            raise ValueError(f"Source symlink/junction is forbidden: {part}")
    if not absolute.is_dir():
        raise ValueError(f"Source directory does not exist: {absolute}")
    return absolute.resolve()


def _check_output_root(path: Path, source: Path) -> Path:
    lexical = Path(os.path.abspath(path))
    resolved = path.resolve()
    for candidate in (lexical, resolved):
        if candidate == source or source in candidate.parents:
            raise ValueError("Output directory must be outside the source tree")
        for ancestor in (candidate, *candidate.parents):
            if os.path.lexists(ancestor / ".git"):
                raise ValueError(f"Output directory has a Git ancestor: {ancestor}")
    return resolved


def _collect_source_files(source: Path) -> list[tuple[str, Path]]:
    pkg = source / "blender_outwars"
    required = (
        source / "LICENSE",
        source / "NOTICE",
        source / "blender_manifest.toml",
        pkg / "__init__.py",
    )
    for req in required:
        if not os.path.lexists(req):
            raise ValueError(f"Missing required extension source: {req.relative_to(source)}")
        if _is_link(req) or not req.is_file():
            raise ValueError(f"Invalid required extension source: {req}")

    files: list[tuple[str, Path]] = [
        ("LICENSE", source / "LICENSE"),
        ("NOTICE", source / "NOTICE"),
        ("blender_manifest.toml", source / "blender_manifest.toml"),
        ("__init__.py", pkg / "__init__.py"),
    ]

    for sub in INCLUDED_SUBPACKAGES:
        sub_dir = pkg / sub
        if not sub_dir.is_dir() or _is_link(sub_dir):
            raise ValueError(f"Missing required subpackage directory: {sub_dir}")
        for directory, dirs, names in os.walk(sub_dir, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for name in sorted(names):
                p = Path(directory) / name
                if _is_link(p):
                    raise ValueError(f"Symlink forbidden in extension tree: {p}")
                if p.suffix == ".py":
                    files.append((p.relative_to(pkg).as_posix(), p))
                elif p.suffix in (".pyc", ".pyo"):
                    continue
                else:
                    raise ValueError(f"Unclassified file in extension package: {p.relative_to(pkg)}")

    return sorted(files, key=lambda item: item[0])


def _patch_manifest_wheels(manifest_text: str, wheel_rel_paths: list[str]) -> bytes:
    if not wheel_rel_paths:
        return manifest_text.encode("utf-8")
    wheels_toml = "wheels = [\n" + "".join(f'    "{p}",\n' for p in wheel_rel_paths) + "]"
    patched, count = re.subn(
        r"(?ms)^wheels\s*=\s*\[.*?\]",
        wheels_toml,
        manifest_text,
        count=1,
    )
    if count == 0:
        patched = manifest_text.rstrip() + "\n\n" + wheels_toml + "\n"
    return patched.encode("utf-8")


def build_extension(
    source_dir: Path,
    output_dir: Path,
    *,
    wheels_dir: Path | None = None,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Build a deterministic Blender 4.2+ extension ZIP and JSON provenance receipt."""
    source = _check_source_root(source_dir)
    output = _check_output_root(output_dir, source)
    source_files = _collect_source_files(source)

    wheel_entries: list[tuple[str, Path]] = []
    if wheels_dir is not None:
        wdir = _check_source_root(wheels_dir)
        for p in sorted(wdir.iterdir()):
            if p.suffix == ".whl" and p.is_file() and not _is_link(p):
                wheel_entries.append((f"wheels/{p.name}", p))

    wheel_manifest_refs = [f"./{arc_name}" for arc_name, _ in wheel_entries]

    payloads: list[tuple[str, bytes]] = []
    records: list[dict[str, Any]] = []

    for arc_name, path in source_files:
        raw = path.read_bytes()
        packaged = raw.replace(b"\r\n", b"\n")
        if arc_name == "blender_manifest.toml" and wheel_manifest_refs:
            packaged = _patch_manifest_wheels(packaged.decode("utf-8"), wheel_manifest_refs)
        payloads.append((arc_name, packaged))
        records.append(
            {
                "source_path": path.relative_to(source).as_posix(),
                "archive_path": arc_name,
                "raw_sha256": hashlib.sha256(raw).hexdigest(),
                "packaged_sha256": hashlib.sha256(packaged).hexdigest(),
                "raw_size": len(raw),
                "packaged_size": len(packaged),
            }
        )

    for arc_name, wpath in wheel_entries:
        raw = wpath.read_bytes()
        payloads.append((arc_name, raw))
        records.append(
            {
                "source_path": wpath.name,
                "archive_path": arc_name,
                "raw_sha256": hashlib.sha256(raw).hexdigest(),
                "packaged_sha256": hashlib.sha256(raw).hexdigest(),
                "raw_size": len(raw),
                "packaged_size": len(raw),
            }
        )

    payloads.sort(key=lambda item: item[0])
    manifest_bytes = dict(payloads)["blender_manifest.toml"]
    _manifest, version, platform_tag = _parse_and_validate_manifest(manifest_bytes)

    stem = f"{EXTENSION_ID}-{version}-{platform_tag}"
    archive = output / f"{stem}.zip"
    receipt = output / f"{stem}.receipt.json"

    output.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        for target in (archive, receipt):
            if os.path.lexists(target):
                raise FileExistsError(f"Output already exists: {target}")

    mode_bin = "wb" if overwrite else "xb"
    with archive.open(mode_bin) as archive_file:
        with zipfile.ZipFile(archive_file, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for arc_name, data in payloads:
                info = zipfile.ZipInfo(arc_name, date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(info, data)

    archive_bytes = archive.read_bytes()
    doc = {
        "schema_version": 1,
        "extension_id": EXTENSION_ID,
        "version": version,
        "platform": platform_tag,
        "normalization": "CRLF to LF (text files)",
        "bundled_wheels": wheel_manifest_refs,
        "archive": {
            "name": archive.name,
            "sha256": hashlib.sha256(archive_bytes).hexdigest(),
            "size": len(archive_bytes),
        },
        "files": records,
    }
    mode_txt = "w" if overwrite else "x"
    with receipt.open(mode_txt, encoding="utf-8", newline="\n") as rf:
        rf.write(json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    return archive, receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to the blender-outwars repository root",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory strictly outside every Git checkout",
    )
    parser.add_argument(
        "--wheels-dir",
        type=Path,
        default=None,
        help="Optional directory of .whl files (e.g. owformats PyO3 wheels) to bundle",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing archive/receipt in output-dir",
    )
    args = parser.parse_args(argv)
    try:
        archive, receipt = build_extension(
            args.source_dir,
            args.output_dir,
            wheels_dir=args.wheels_dir,
            overwrite=args.overwrite,
        )
        validation = validate_extension_zip(archive)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Build failed: {exc}\n")

    print(
        json.dumps(
            {
                "archive": str(archive),
                "receipt": str(receipt),
                "validation": validation,
            },
            indent=2,
        )
    )
    return 0 if validation["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
