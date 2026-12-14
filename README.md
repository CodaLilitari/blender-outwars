# Blender Outwars (`blender-outwars`)

GPL-3.0 Blender 4.2+ extension, standalone Python + NumPy model/texture/animation audit suite, glTF 2.0 converter, and companion MCP server for **Outwars (1998)** and **OpenOutwars**.

Modelled on the [Blender-Sith](https://github.com/CodaLilitari/blender-sith) architecture:
- **Blender 4.2+ Extension (`blender_outwars/addon/`)**: import/export `.DPC` models, units, structures, and levels with paired `.TPC` textures, import/export `motion.ff` / `.MC` armatures & animations, convert directly to glTF 2.0 for the OpenOutwars Enhanced Renderer, and run in-Blender audits from the 3D View **Outwars** sidebar panel.
- **Standalone Python + NumPy Core & Audits (`blender_outwars/core/`, `blender_outwars/audits/`)**: runs in plain Python 3.11+ with NumPy **without Blender**, validating retail limits, bounding spheres, geometry quality (degenerate/non-manifold/winding), UVs, textures, palettes, heightfields, and motion pops/skeleton bindings with SHA-256 receipts.
- **Companion MCP Server (`blender_outwars/mcp_server.py` / `blender-outwars-mcp`)**: local JSON-RPC 2.0 / MCP stdio server executing bounded, path-sandboxed inspect, audit, OBJ/glTF/BVH export, and package validation jobs with JSON Schemas (Draft 2020-12) and SHA-256 input/output receipts.

## License & `owformats` Boundary

- This repository is licensed under the **GNU General Public License, Version 3.0 or later (`GPL-3.0-or-later`)** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)), because Blender add-ons built on Blender's Python API (`bpy`) are treated as GPL.
- The OpenOutwars Rust format crate **`owformats`** remains **Apache-2.0**. `blender_manifest.toml` includes a `wheels` slot populated by `tools/build_extension.py --wheels-dir` for platform `owformats` PyO3 wheels, while `blender_outwars/core/` ships a complete built-in pure-Python + NumPy fallback backend when no wheel is installed.
- This repository contains **zero game data**.

## Supported Formats

| Format | Read | Write | Export / Interop |
| --- | --- | --- | --- |
| `.DPC` (`DCPM` v0x43) | All opcodes (`0,1,2,3,4,5,6,7,8,9,11,12,13,15`), meshes, normals, UVs, spheres, heightfields | Pointer-relocated binary `.DPC` | Wavefront `.OBJ`/`.MTL`, **glTF 2.0** (`.glb`/`.gltf`), Blender scene |
| `.TPC` (`TCPM` v0x43) | 8-bit paletted TIM, shared palettes, flags `0x10/0x20/0x40/0x80` | 8-bit paletted RGB555 `.TPC` with quantizer | RGBA NumPy, `.PNG`, embedded glTF PNG, Blender images |
| `.MC` / `motion.ff` | 19-vector frames, `-578.56` root Y offset, 4096-step shortest-arc sampling | Binary `.MC` (`0xBFF7` pad) | BioVision `.BVH` (export & import back to `.MC`), glTF animation, Blender Armature/Action |
| `.FF` archives | Case-insensitive index & extraction (`units.ff`, `motion.ff`, `shelldb/*.ff`) | Sorted `.FF` packer | Direct archive reading in audits & MCP |

## Quick Start

### Standalone Audits (No Blender Required)

```bash
python3 -m blender_outwars.audits dpc /path/to/structs/mik01.dpc --tpc /path/to/structs/mik01.tpc --target retail_env
python3 -m blender_outwars.audits tpc /path/to/structs/mik01.tpc --dpc /path/to/structs/mik01.dpc
python3 -m blender_outwars.audits motion /path/to/motion.ff --entry mwalk1.mc --dpc /path/to/scout_ma.dpc
```

### Companion MCP Server

```bash
python3 -m blender_outwars.mcp_server \
  --allow-root /path/to/authorized-assets \
  --job-root /tmp/blender-outwars-jobs
```

### Building the Blender 4.2+ Extension `.zip`

```bash
python3 tools/build_extension.py \
  --output-dir /tmp/blender-outwars-dist \
  --overwrite
```

The packager refuses to write inside any Git checkout, normalizes CRLF to LF, fixes ZIP timestamps for deterministic SHA-256 builds, and writes a `.receipt.json` beside the archive.

### Running Tests

```bash
python3 -B -m unittest discover -s tests -v
# Optional read-only real GOG tests:
OW_TEST_GAME_DIR=/path/to/outwars-gog python3 -B -m unittest discover -s tests -v
```
