---
name: blender-outwars
description: Use the GPL-3.0 Blender Outwars extension, standalone Python/NumPy model & animation audits, glTF 2.0 exporter, and companion MCP server (`blender-outwars-mcp`) to inspect, validate, convert, and package Outwars (1998) / OpenOutwars `.DPC`, `.TPC`, `.MC`, and `.FF` assets.
---

# Blender Outwars Agent Skill

Use this guide when auditing, converting, or packaging Outwars `.DPC` models/levels, `.TPC` textures, `.MC` / `motion.ff` marine animations, or OpenOutwars Enhanced Renderer glTF 2.0 replacement assets.

## Non-Negotiable Rules

1. **Zero game assets in Git:** Never commit retail `.dpc`, `.tpc`, `.ff`, `.mc`, extracted PNGs, OBJs, glTFs, or `.zip` packages. Treat `outwars-gog/` as strictly read-only.
2. **Never overwrite inputs:** Audits are strictly read-only. Exports (`export_obj`, `export_gltf`, `export_bvh`) and MCP jobs always write to a new external output/job directory and emit SHA-256 receipts.
3. **Report verdicts accurately:** An MCP tool's `status: "passed"` means the job completed cleanly; the model verdict lives at `audit.status` (`within_limits`, `review`, `over_limits`, `consistent`, `incompatible`). Always quote SHA-256 receipts and counts.
4. **License boundary:** `blender-outwars` is **GPL-3.0-or-later** (required for Blender `bpy` add-ons). Optional `owformats` Rust PyO3 wheels stay **Apache-2.0** and are bundled only during platform packaging (`--wheels-dir`).

## 1. Standalone Python + NumPy Audits (No Blender Required)

```bash
# Audit an environment .DPC with its paired .TPC
python3 -m blender_outwars.audits dpc /path/to/mik01.dpc --tpc /path/to/mik01.tpc --target retail_env

# Audit a .TPC texture package (512-slot global table, RGB555 palettes, 0x10 keys)
python3 -m blender_outwars.audits tpc /path/to/mik01.tpc --dpc /path/to/mik01.dpc

# Audit a marine animation clip directly inside motion.ff bound to a skeleton .DPC
python3 -m blender_outwars.audits motion /path/to/motion.ff --entry mwalk1.mc --dpc /path/to/scout_ma.dpc

# Combined package audit
python3 -m blender_outwars.audits package /path/to/model.dpc --tpc /path/to/model.tpc --target retail_unit
```

Key engine limits checked automatically:
- **`.DPC` (`retail_unit` / `retail_env` / `enhanced`):** version `0x43`, binary child counts (`<=255` u8, `2` for zones), bone channels `0..18`, structure switch table (`4901..4912` `<=32`), unique mesh vertices (`<=512`), polygons (`<=512`), mesh & group bounding spheres, degenerate/zero-area polygons, non-manifold edges, inconsistent winding, face/vertex normals, UV bounds vs repeat flag, heightfield grids.
- **`.TPC`:** retail 512-slot `g_textures` limit, even width, `<=512x512`, power-of-two advisory, 8-bit TIM mode, 256-entry palette validity, `0x10` see-through `0x0000` palette key presence.
- **`.MC` / `motion.ff`:** frame count budget, trailing uncounted bytes (e.g. `fstand2.mc`), vectorized shortest-arc angle pops, root jumps, optional loop-seam check, and skeleton bone binding against `.DPC` (noting stock unused channels `3, 4, 8`).

## 2. Format Conversion & Enhanced Renderer glTF 2.0

```python
from blender_outwars.core import FfArchive, parse_dpc, parse_tpc, parse_mc, export_gltf, export_bvh, extract_skeleton

u_arc = FfArchive.from_file("/path/to/units.ff")
m_arc = FfArchive.from_file("/path/to/motion.ff")
dpc = parse_dpc(u_arc.read_entry("scout_ma.dpc"))
tpc = parse_tpc(u_arc.read_entry("scout_ma.tpc"))
motion = parse_mc(m_arc.read_entry("mwalk1.mc"), source_name="mwalk1.mc")

# Export animated textured GLB for OpenOutwars Enhanced Renderer
export_gltf(dpc, "/tmp/out/scout_ma.glb", tpc=tpc, motion=motion, source_name="scout_ma.dpc")

# Export BioVision BVH animation
export_bvh(motion, extract_skeleton(dpc), "/tmp/out/mwalk1.bvh")
```

## 3. Companion MCP Server (`blender-outwars-mcp`)

Launch with explicit read roots and an external job directory:

```bash
python3 -m blender_outwars.mcp_server \
  --allow-root /path/to/authorized-assets \
  --job-root /tmp/blender-outwars-jobs
```

Exposed tools (all return structured JSON + input/output SHA-256 receipts):
- `server_info`
- `inspect_dpc`, `audit_dpc`
- `audit_tpc`
- `inspect_motion`, `audit_motion`
- `export_obj`, `export_gltf`, `export_bvh`
- `validate_package` (validates either a built Blender extension `.zip` or a `.dpc`/`.tpc`/`.mc` asset set)

Path sandbox refuses relative paths, `..`, symlinks/junctions, files outside `allowed_roots`, and files over `max_input_bytes` (64 MiB default).

## 4. Building & Validating the Blender 4.2+ Extension `.zip`

Always target an output folder outside every Git repository:

```bash
python3 tools/build_extension.py \
  --output-dir /root/openoutwars-build/blender-outwars \
  --overwrite
```

To bundle platform `owformats` PyO3 wheels (Apache-2.0):

```bash
python3 tools/build_extension.py \
  --output-dir /root/openoutwars-build/blender-outwars \
  --wheels-dir /root/openoutwars-build/wheels \
  --overwrite
```

This produces a deterministic `<id>-<version>-<platform>.zip` plus `<id>-<version>-<platform>.receipt.json` and runs structural, manifest, and Python AST validation on the resulting archive.
