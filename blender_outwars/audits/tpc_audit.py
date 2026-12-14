# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone Python + NumPy audit for Outwars `.TPC` texture packages."""
from __future__ import annotations

import collections
from pathlib import Path
from typing import Any

import numpy as np

from ..core.dpc import DpcFile, OP_MESH, parse_dpc
from ..core.tpc import (
    FLAG_8BPP,
    FLAG_SEE_THROUGH,
    TPC_MAX_DIMENSION,
    TPC_MAX_TABLE_SLOTS,
    TPC_VERSION,
    TpcFile,
    parse_tpc,
)
from .common import AUDIT_SCHEMA, DETAIL_LIMIT, FindingCollector, make_receipt, runtime_metadata


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def audit_tpc(
    tpc: TpcFile,
    *,
    dpc: DpcFile | None = None,
    receipts: dict[str, Any] | None = None,
    detail_limit: int = DETAIL_LIMIT,
) -> dict[str, Any]:
    """Audit a decoded `TpcFile` against Outwars texture-table and palette rules."""
    fc = FindingCollector(detail_limit=detail_limit)
    limits = {
        "max_table_slots": TPC_MAX_TABLE_SLOTS,
        "max_dimension": TPC_MAX_DIMENSION,
        "palette_colours": 256,
        "bits_per_pixel": 8,
    }

    if tpc.version != TPC_VERSION:
        fc.add(
            "unexpected_version",
            "error",
            f".tpc version {tpc.version:#x} != {TPC_VERSION:#x}",
            version=tpc.version,
        )

    count = len(tpc.textures)
    if count > TPC_MAX_TABLE_SLOTS:
        fc.add(
            "too_many_textures",
            "error",
            f".tpc contains {count} textures; retail g_textures table holds {TPC_MAX_TABLE_SLOTS}",
            count=count,
            limit=TPC_MAX_TABLE_SLOTS,
        )
    elif count > 384:
        fc.add(
            "high_texture_table_usage",
            "warning",
            f".tpc uses {count}/{TPC_MAX_TABLE_SLOTS} global texture slots, leaving limited room for unit models",
            count=count,
            limit=TPC_MAX_TABLE_SLOTS,
        )

    size_hist: dict[str, int] = collections.Counter()
    own_palettes = 0
    shared_palettes = 0
    see_through_count = 0
    unfiltered_count = 0
    total_texels = 0

    for tex in tpc.textures:
        size_hist[f"{tex.width}x{tex.height}"] += 1
        total_texels += tex.width * tex.height
        if tex.owns_palette:
            own_palettes += 1
        else:
            shared_palettes += 1
        if tex.is_see_through:
            see_through_count += 1
        if tex.is_unfiltered:
            unfiltered_count += 1

        if (tex.flags & 3) != FLAG_8BPP:
            fc.add(
                "unsupported_pixel_mode",
                "error",
                f"Texture {tex.index} pixel mode {tex.flags & 3} is not 8-bit",
                texture=tex.index,
                flags=tex.flags,
            )
        if tex.width <= 0 or tex.height <= 0:
            fc.add(
                "non_positive_dimensions",
                "error",
                f"Texture {tex.index} has invalid dimensions {tex.width}x{tex.height}",
                texture=tex.index,
                size=[tex.width, tex.height],
            )
        else:
            if tex.width % 2 != 0:
                fc.add(
                    "odd_width",
                    "error",
                    f"Texture {tex.index} width {tex.width} is odd (TIM requires even 8-bit width)",
                    texture=tex.index,
                    width=tex.width,
                )
            if tex.width > TPC_MAX_DIMENSION or tex.height > TPC_MAX_DIMENSION:
                fc.add(
                    "dimension_over_limit",
                    "error",
                    f"Texture {tex.index} size {tex.width}x{tex.height} exceeds {TPC_MAX_DIMENSION}x{TPC_MAX_DIMENSION}",
                    texture=tex.index,
                    size=[tex.width, tex.height],
                    limit=TPC_MAX_DIMENSION,
                )
            if not _is_power_of_two(tex.width) or not _is_power_of_two(tex.height):
                fc.add(
                    "non_power_of_two",
                    "warning",
                    f"Texture {tex.index} size {tex.width}x{tex.height} is not power-of-two",
                    texture=tex.index,
                    size=[tex.width, tex.height],
                )

        if not (0 <= tex.palette_owner < count) or tpc.textures[tex.palette_owner].palette is None:
            fc.add(
                "invalid_palette_owner",
                "error",
                f"Texture {tex.index} references palette owner {tex.palette_owner} without a palette",
                texture=tex.index,
                palette_owner=tex.palette_owner,
            )
        else:
            pal = tpc.resolved_palette(tex.index)
            if pal.shape != (256,):
                fc.add(
                    "invalid_palette_length",
                    "error",
                    f"Texture {tex.index} palette has {len(pal)} entries (expected 256)",
                    texture=tex.index,
                    palette_length=len(pal),
                )
            elif tex.flags & FLAG_SEE_THROUGH:
                if not bool(np.any(pal == 0)):
                    fc.add(
                        "see_through_missing_key",
                        "warning",
                        f"Texture {tex.index} sets SEE_THROUGH (0x10) but colour 0x0000 is absent from its palette",
                        texture=tex.index,
                    )

    unused_textures: list[int] = []
    if dpc is not None:
        if dpc.timestamp and tpc.timestamp and dpc.timestamp != tpc.timestamp:
            fc.add(
                "dpc_timestamp_mismatch",
                "warning",
                f".tpc timestamp ({tpc.timestamp}) != paired .dpc timestamp ({dpc.timestamp})",
                tpc_timestamp=tpc.timestamp,
                dpc_timestamp=dpc.timestamp,
            )
        referenced: set[int] = set()
        for node in dpc.nodes.values():
            if node.opcode == OP_MESH and node.mesh is not None:
                for poly in node.mesh.polygons:
                    if poly.texture is not None:
                        referenced.add(poly.texture)
        unused_textures = sorted(set(range(count)) - referenced)
        if unused_textures:
            fc.add(
                "unused_textures",
                "info",
                f"{len(unused_textures)} of {count} textures are not referenced by the paired .dpc",
                unused_count=len(unused_textures),
                sample_indices=unused_textures[:16],
            )

    if fc.has_errors():
        status = "over_limits"
    elif fc.has_warnings():
        status = "review"
    else:
        status = "within_limits"

    return {
        "schema": AUDIT_SCHEMA,
        "kind": "tpc",
        "status": status,
        "runtime": runtime_metadata(),
        "receipts": receipts or {},
        "limits": limits,
        "summary": {
            "version": tpc.version,
            "timestamp": tpc.timestamp,
            "texture_count": count,
            "own_palettes": own_palettes,
            "shared_palettes": shared_palettes,
            "see_through_textures": see_through_count,
            "unfiltered_textures": unfiltered_count,
            "total_texels": total_texels,
            "size_histogram": dict(size_hist.most_common()),
            "unused_texture_count": len(unused_textures),
        },
        "severity_counts": dict(fc.severity_counts),
        "issue_counts": dict(sorted(fc.issue_counts.items())),
        "findings": fc.findings,
        "findings_truncated": fc.truncated,
        "warnings": fc.summary_warnings(),
    }


def audit_tpc_file(
    tpc_path: str | Path,
    *,
    dpc_path: str | Path | None = None,
) -> dict[str, Any]:
    tp = Path(tpc_path)
    tpc_bytes = tp.read_bytes()
    tpc = parse_tpc(tpc_bytes)
    receipts: dict[str, Any] = {"tpc": make_receipt("tpc", path=tp, data=tpc_bytes)}
    dpc: DpcFile | None = None
    if dpc_path is not None:
        dp = Path(dpc_path)
        dpc_bytes = dp.read_bytes()
        dpc = parse_dpc(dpc_bytes)
        receipts["dpc"] = make_receipt("dpc", path=dp, data=dpc_bytes)
    return audit_tpc(tpc, dpc=dpc, receipts=receipts)
