# SPDX-License-Identifier: GPL-3.0-or-later
"""Outwars `.TPC` texture package reader, writer, and RGBA/PNG codec.

Follows `tpc_load` (`0x4D3BE8`) and `pixel16_to_rgb` (`0x4E813C`):
- Header: magic `TCPM`, version `0x43`, Unix timestamp (`u32`), texture count (`u32`).
- Each texture record starts with `u32 record_size` (next record advances by
  `4 + (record_size & ~3)`), followed by a SingleTrac-extended PlayStation TIM:
  - `u32 tim_id = 0x10`, `u32 flags`:
    - bits 0..1 == `1`: 8-bit paletted mode (width stored in 16-bit units -> width*2 px)
    - bit 3 (`0x08`): has its own 256-entry 15-bit RGB555 palette block;
      otherwise a `u32` texture index whose palette this texture borrows.
    - `0x10` (`SEE_THROUGH`): palette colour `0x0000` is transparent.
    - `0x20` (`FLAG_INPLACE_565`): software renderer converts palette 555->565 in place.
    - `0x40` (`FLAG_NO_DOWNSCALE`): Direct3D texture memory fitter skips downscaling.
    - `0x80` (`FLAG_NO_FILTER`): Direct3D uses nearest-neighbour filtering.
- Colour bit order (reversed from PS1): Red bits 10..14, Green bits 5..9, Blue bits 0..4.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
import time
import zlib

import numpy as np

TPC_MAGIC = b"TCPM"
TPC_VERSION = 0x43
TIM_ID = 0x10
TPC_MAX_TABLE_SLOTS = 512
TPC_MAX_DIMENSION = 512

FLAG_8BPP = 0x01
FLAG_OWN_PALETTE = 0x08
FLAG_SEE_THROUGH = 0x10
FLAG_INPLACE_565 = 0x20
FLAG_NO_DOWNSCALE = 0x40
FLAG_NO_FILTER = 0x80

FLAG_NAMES = {
    FLAG_SEE_THROUGH: "see-through",
    FLAG_INPLACE_565: "inplace-565",
    FLAG_NO_DOWNSCALE: "no-downscale",
    FLAG_NO_FILTER: "unfiltered",
}


@dataclass
class TpcTexture:
    """Single 8-bit paletted texture entry inside a `.TPC` file."""

    index: int
    width: int
    height: int
    flags: int
    palette_owner: int
    palette: np.ndarray | None  # uint16[256] when owns palette, else None
    pixels: np.ndarray          # uint8[height, width]
    raw_offset: int = 0
    raw_size: int = 0

    @property
    def owns_palette(self) -> bool:
        return bool(self.flags & FLAG_OWN_PALETTE) and self.palette is not None

    @property
    def is_see_through(self) -> bool:
        return bool(self.flags & FLAG_SEE_THROUGH)

    @property
    def is_unfiltered(self) -> bool:
        return bool(self.flags & FLAG_NO_FILTER)

    def flag_labels(self) -> list[str]:
        return [name for bit, name in FLAG_NAMES.items() if self.flags & bit]


@dataclass
class TpcFile:
    """Decoded `.TPC` texture package."""

    textures: list[TpcTexture]
    timestamp: int = 0
    version: int = TPC_VERSION

    @classmethod
    def from_bytes(cls, data: bytes) -> "TpcFile":
        return parse_tpc(data)

    @classmethod
    def from_file(cls, path: str | Path) -> "TpcFile":
        return parse_tpc(Path(path).read_bytes())

    def to_bytes(self) -> bytes:
        return write_tpc(self)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.to_bytes())
        return out

    def resolved_palette(self, index: int) -> np.ndarray:
        """Return uint16[256] RGB555 palette for texture `index`."""
        tex = self.textures[index]
        owner = self.textures[tex.palette_owner]
        if owner.palette is None:
            raise ValueError(f"Texture {index} references owner {tex.palette_owner} with no palette")
        return owner.palette

    def rgba_array(self, index: int) -> np.ndarray:
        """Decode texture `index` into a uint8 `(height, width, 4)` RGBA NumPy array."""
        tex = self.textures[index]
        pal = self.resolved_palette(index).astype(np.uint32)
        r = (((pal >> 10) & 31) * 255 // 31).astype(np.uint8)
        g = (((pal >> 5) & 31) * 255 // 31).astype(np.uint8)
        b = ((pal & 31) * 255 // 31).astype(np.uint8)
        if tex.flags & FLAG_SEE_THROUGH:
            a = np.where(pal == 0, np.uint8(0), np.uint8(255))
        else:
            a = np.full(256, 255, dtype=np.uint8)
        lut = np.stack((r, g, b, a), axis=-1)  # (256, 4)
        return lut[tex.pixels]

    def rgba_bytes(self, index: int) -> bytes:
        return self.rgba_array(index).tobytes()

    def export_png(self, index: int, path: str | Path) -> Path:
        return write_png(path, self.rgba_array(index))


def parse_tpc(data: bytes) -> TpcFile:
    """Parse a binary `.TPC` buffer into a `TpcFile`."""
    if len(data) < 16 or data[:4] != TPC_MAGIC:
        raise ValueError("Not a .tpc file (missing TCPM magic)")
    version, timestamp, count = struct.unpack_from("<III", data, 4)
    if version != TPC_VERSION:
        raise ValueError(f"Unsupported .tpc version {version:#x} (expected {TPC_VERSION:#x})")

    textures: list[TpcTexture] = []
    o = 0x10
    for i in range(count):
        if o + 12 > len(data):
            raise ValueError(f"Texture {i} truncated at offset {o:#x}")
        rec_size, tim_id, flags = struct.unpack_from("<III", data, o)
        if tim_id != TIM_ID:
            raise ValueError(f"Texture {i} at {o:#x}: TIM id {tim_id:#x}, expected 0x10")
        if (flags & 3) != FLAG_8BPP:
            raise ValueError(f"Texture {i} at {o:#x}: pixel mode {flags & 3} is not 8-bit")
        q = o + 0x0C
        if flags & FLAG_OWN_PALETTE:
            if q + 12 > len(data):
                raise ValueError(f"Texture {i} palette header truncated")
            pal_len, _px, _py, colours, rows = struct.unpack_from("<IHHHH", data, q)
            if colours * rows < 256 or q + pal_len > len(data):
                raise ValueError(f"Texture {i}: invalid palette ({colours}x{rows}, len={pal_len})")
            pal = np.frombuffer(data, dtype="<u2", count=256, offset=q + 12).copy()
            owner = i
            q += pal_len
        else:
            if q + 4 > len(data):
                raise ValueError(f"Texture {i} palette owner index truncated")
            pal = None
            owner = struct.unpack_from("<I", data, q)[0]
            q += 4

        if q + 12 > len(data):
            raise ValueError(f"Texture {i} image header truncated")
        img_len, _ix, _iy, width_u16, height = struct.unpack_from("<IHHHH", data, q)
        width = width_u16 * 2
        pixel_count = width * height
        if img_len != 12 + pixel_count or q + img_len > len(data):
            raise ValueError(
                f"Texture {i} at {o:#x}: image block length {img_len} != {12 + pixel_count}"
            )
        pixels = np.frombuffer(
            data, dtype=np.uint8, count=pixel_count, offset=q + 12
        ).reshape((height, width)).copy()
        textures.append(
            TpcTexture(
                index=i,
                width=width,
                height=height,
                flags=flags,
                palette_owner=owner,
                palette=pal,
                pixels=pixels,
                raw_offset=o,
                raw_size=rec_size,
            )
        )
        o += 4 + (rec_size & ~3)

    if o != len(data):
        raise ValueError(f".tpc records end at {o:#x}, file size is {len(data):#x}")

    for tex in textures:
        if tex.palette_owner >= count or textures[tex.palette_owner].palette is None:
            raise ValueError(
                f"Texture {tex.index}: palette owner {tex.palette_owner} has no palette"
            )
    return TpcFile(textures=textures, timestamp=timestamp, version=version)


def write_tpc(tpc: TpcFile) -> bytes:
    """Serialize a `TpcFile` into valid binary `.TPC` bytes."""
    timestamp = tpc.timestamp or int(time.time())
    chunks = [struct.pack("<4sIII", TPC_MAGIC, tpc.version, timestamp, len(tpc.textures))]
    for i, tex in enumerate(tpc.textures):
        if tex.width <= 0 or tex.height <= 0 or (tex.width % 2) != 0:
            raise ValueError(
                f"Texture {i} dimensions {tex.width}x{tex.height} must be positive with even width"
            )
        if tex.pixels.shape != (tex.height, tex.width):
            raise ValueError(
                f"Texture {i} pixel array shape {tex.pixels.shape} != {(tex.height, tex.width)}"
            )
        flags = (tex.flags & ~0x03) | FLAG_8BPP
        if tex.palette is not None:
            flags |= FLAG_OWN_PALETTE
            pal = np.asarray(tex.palette, dtype="<u2")
            if pal.shape != (256,):
                raise ValueError(f"Texture {i} palette must have 256 entries, got {pal.shape}")
            pal_block = struct.pack("<IHHHH", 12 + 512, 0, 0, 256, 1) + pal.tobytes()
        else:
            flags &= ~FLAG_OWN_PALETTE
            if not (0 <= tex.palette_owner < len(tpc.textures)):
                raise ValueError(f"Texture {i} invalid palette_owner {tex.palette_owner}")
            pal_block = struct.pack("<I", tex.palette_owner)

        pix_bytes = np.ascontiguousarray(tex.pixels, dtype=np.uint8).tobytes()
        img_block = struct.pack(
            "<IHHHH", 12 + len(pix_bytes), 0, 0, tex.width // 2, tex.height
        ) + pix_bytes

        body = struct.pack("<II", TIM_ID, flags) + pal_block + img_block
        pad = (-len(body)) & 3
        if pad:
            body += b"\x00" * pad
        chunks.append(struct.pack("<I", len(body)) + body)
    return b"".join(chunks)


def rgb888_to_rgb555(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 `(..., 3)` RGB array to Outwars RGB555 (`R:10-14, G:5-9, B:0-4`)."""
    arr = np.asarray(rgb, dtype=np.uint32)
    r = (arr[..., 0] * 31 + 127) // 255
    g = (arr[..., 1] * 31 + 127) // 255
    b = (arr[..., 2] * 31 + 127) // 255
    return ((r << 10) | (g << 5) | b).astype("<u2")


def encode_rgba_to_tpc_texture(
    rgba: np.ndarray,
    *,
    index: int = 0,
    flags: int = FLAG_8BPP | FLAG_OWN_PALETTE,
    alpha_threshold: int = 128,
) -> TpcTexture:
    """Quantize an RGBA `(H, W, 4)` image into an 8-bit paletted `TpcTexture`.

    When transparent pixels (`alpha < alpha_threshold`) exist or `FLAG_SEE_THROUGH`
    is set, palette index 0 is reserved as `0x0000` and non-transparent pure-black
    pixels are nudged to `0x0001` so they never punch holes under `FLAG_SEE_THROUGH`.
    """
    arr = np.asarray(rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"Expected (H, W, 3|4) array, got {arr.shape}")
    height, width = arr.shape[:2]
    if width % 2 != 0:
        raise ValueError(f".TPC requires even texture width; got {width}x{height}")
    if arr.shape[2] == 3:
        alpha = np.full((height, width), 255, dtype=np.uint8)
        rgb = arr
    else:
        rgb = arr[..., :3]
        alpha = arr[..., 3]

    transparent_mask = alpha < alpha_threshold
    has_transparency = bool(np.any(transparent_mask)) or bool(flags & FLAG_SEE_THROUGH)
    out_flags = (flags & ~0x03) | FLAG_8BPP | FLAG_OWN_PALETTE
    if has_transparency:
        out_flags |= FLAG_SEE_THROUGH

    max_opaque_colors = 255 if has_transparency else 256
    opaque_rgb = rgb[~transparent_mask]

    palette = np.zeros(256, dtype="<u2")
    pixels = np.zeros((height, width), dtype=np.uint8)

    if opaque_rgb.size == 0:
        return TpcTexture(
            index=index,
            width=width,
            height=height,
            flags=out_flags,
            palette_owner=index,
            palette=palette,
            pixels=pixels,
        )

    # Quantize opaque pixels to at most `max_opaque_colors` RGB555 colours.
    opaque_555 = rgb888_to_rgb555(opaque_rgb)
    if has_transparency:
        # Avoid colliding with transparent key 0x0000.
        opaque_555 = np.where(opaque_555 == 0, np.uint16(1), opaque_555)

    unique_vals, inverse = np.unique(opaque_555, return_inverse=True)
    slot_offset = 1 if has_transparency else 0

    if len(unique_vals) <= max_opaque_colors:
        palette[slot_offset : slot_offset + len(unique_vals)] = unique_vals
        opaque_indices = (inverse + slot_offset).astype(np.uint8)
    else:
        # Median-cut / Pillow quantizer fallback for >255 unique RGB555 colours.
        opaque_indices, chosen_pal = _quantize_opaque(
            opaque_rgb, max_opaque_colors, avoid_zero=has_transparency
        )
        palette[slot_offset : slot_offset + len(chosen_pal)] = chosen_pal
        opaque_indices = (opaque_indices + slot_offset).astype(np.uint8)

    pixels[~transparent_mask] = opaque_indices
    if has_transparency:
        pixels[transparent_mask] = 0
        palette[0] = 0

    return TpcTexture(
        index=index,
        width=width,
        height=height,
        flags=out_flags,
        palette_owner=index,
        palette=palette,
        pixels=pixels,
    )


def _quantize_opaque(
    opaque_rgb: np.ndarray, max_colors: int, *, avoid_zero: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize `(N, 3)` uint8 RGB pixels into `<= max_colors` RGB555 entries."""
    try:
        from PIL import Image  # type: ignore

        n = len(opaque_rgb)
        img = Image.fromarray(opaque_rgb.reshape((1, n, 3)), mode="RGB")
        quant = img.quantize(colors=max_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        raw_pal = quant.getpalette()[: max_colors * 3]
        pal_rgb = np.array(raw_pal, dtype=np.uint8).reshape((-1, 3))
        pal_555 = rgb888_to_rgb555(pal_rgb)
        if avoid_zero:
            pal_555 = np.where(pal_555 == 0, np.uint16(1), pal_555)
        indices = np.array(quant, dtype=np.uint8).reshape((n,))
        return indices, pal_555
    except ImportError:
        pass

    # Pure-NumPy fallback: popularity + nearest-color in RGB555 space.
    vals = rgb888_to_rgb555(opaque_rgb)
    if avoid_zero:
        vals = np.where(vals == 0, np.uint16(1), vals)
    uniq, counts = np.unique(vals, return_counts=True)
    top_order = np.argsort(-counts)[:max_colors]
    pal_555 = uniq[top_order]

    pr = ((pal_555.astype(np.int32) >> 10) & 31)
    pg = ((pal_555.astype(np.int32) >> 5) & 31)
    pb = (pal_555.astype(np.int32) & 31)
    pal_vec = np.stack((pr, pg, pb), axis=-1)  # (K, 3)

    vr = ((vals.astype(np.int32) >> 10) & 31)
    vg = ((vals.astype(np.int32) >> 5) & 31)
    vb = (vals.astype(np.int32) & 31)
    pix_vec = np.stack((vr, vg, vb), axis=-1)  # (N, 3)

    # Chunked nearest-neighbour to keep memory bounded.
    out = np.empty(len(vals), dtype=np.uint8)
    chunk = 8192
    for start in range(0, len(vals), chunk):
        sub = pix_vec[start : start + chunk, None, :] - pal_vec[None, :, :]
        dist2 = np.sum(sub * sub, axis=-1)
        out[start : start + chunk] = np.argmin(dist2, axis=-1).astype(np.uint8)
    return out, pal_555


def write_png(path: str | Path, rgba: np.ndarray) -> Path:
    """Write a uint8 `(H, W, 4)` RGBA NumPy array to PNG (stdlib zlib only)."""
    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"write_png expects (H, W, 4) uint8 array, got {arr.shape}")
    height, width, _ = arr.shape

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body))
            + kind
            + body
            + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
        )

    # Prepend filter byte 0 to every scanline with NumPy.
    rows = np.empty((height, width * 4 + 1), dtype=np.uint8)
    rows[:, 0] = 0
    rows[:, 1:] = arr.reshape((height, width * 4))
    compressed = zlib.compress(rows.tobytes(), level=6)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png_bytes = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", compressed) + chunk(b"IEND", b"")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(png_bytes)
    return out


def read_png(path: str | Path) -> np.ndarray:
    """Read a PNG file into a uint8 `(H, W, 4)` RGBA NumPy array."""
    p = Path(path)
    try:
        from PIL import Image  # type: ignore

        with Image.open(p) as img:
            return np.array(img.convert("RGBA"), dtype=np.uint8)
    except ImportError:
        return _read_png_stdlib(p.read_bytes())


def _read_png_stdlib(data: bytes) -> np.ndarray:
    """Minimal stdlib PNG decoder supporting 8-bit RGB/RGBA non-interlaced PNGs."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Not a PNG file")
    pos = 8
    width = height = bit_depth = color_type = 0
    idat = bytearray()
    while pos + 8 <= len(data):
        length, kind = struct.unpack_from(">I4s", data, pos)
        body = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", body
            )
            if bit_depth != 8 or comp != 0 or filt != 0 or interlace != 0:
                raise ValueError("Stdlib PNG reader supports only 8-bit non-interlaced PNGs")
        elif kind == b"IDAT":
            idat.extend(body)
        elif kind == b"IEND":
            break

    channels = {2: 3, 6: 4}.get(color_type)
    if channels is None:
        raise ValueError(f"Unsupported PNG color type {color_type} without Pillow")
    raw = zlib.decompress(bytes(idat))
    stride = width * channels
    out = np.zeros((height, stride), dtype=np.uint8)
    for y in range(height):
        f = raw[y * (stride + 1)]
        row = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=y * (stride + 1) + 1).copy()
        prev = out[y - 1] if y > 0 else np.zeros(stride, dtype=np.uint8)
        if f == 0:
            out[y] = row
        elif f == 1:
            for x in range(channels, stride):
                row[x] = (int(row[x]) + int(row[x - channels])) & 0xFF
            out[y] = row
        elif f == 2:
            out[y] = ((row.astype(np.uint16) + prev.astype(np.uint16)) & 0xFF).astype(np.uint8)
        elif f == 3:
            for x in range(stride):
                left = int(row[x - channels]) if x >= channels else 0
                row[x] = (int(row[x]) + ((left + int(prev[x])) >> 1)) & 0xFF
            out[y] = row
        elif f == 4:
            for x in range(stride):
                a = int(row[x - channels]) if x >= channels else 0
                b = int(prev[x])
                c = int(prev[x - channels]) if x >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[x] = (int(row[x]) + pr) & 0xFF
            out[y] = row
        else:
            raise ValueError(f"Invalid PNG filter {f}")

    img = out.reshape((height, width, channels))
    if channels == 3:
        alpha = np.full((height, width, 1), 255, dtype=np.uint8)
        img = np.concatenate((img, alpha), axis=-1)
    return img
