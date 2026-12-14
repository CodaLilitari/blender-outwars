# SPDX-License-Identifier: GPL-3.0-or-later
"""Outwars `.FF` archive reader and packer (`units.ff`, `motion.ff`, `shelldb/*.ff`).

Binary layout matching `ff_open` (`0x4CD344`) and `ff_open_entry` (`0x4CD5E8`):
    u32 count                         # table entries including final sentinel
    count * { u32 offset;             # absolute offset into file
              char name[40]; }        # NUL-padded, sorted case-insensitively
    data ...

The final entry is a sentinel with an empty name and `offset == len(data)`.
"""
from __future__ import annotations

from dataclasses import dataclass
import fnmatch
from pathlib import Path
import struct
from typing import Mapping, Sequence

FF_ENTRY_STRUCT = struct.Struct("<I40s")
MAX_ENTRY_NAME_LEN = 39


@dataclass(frozen=True)
class FfEntry:
    name: str
    offset: int
    size: int


class FfArchive:
    """Read-only view over an Outwars `.FF` archive."""

    def __init__(self, data: bytes, source_name: str = "<memory>") -> None:
        self.data = data
        self.source_name = source_name
        self.entries: list[FfEntry] = _parse_table(data)
        self._by_lower: dict[str, FfEntry] = {e.name.lower(): e for e in self.entries}

    @classmethod
    def from_bytes(cls, data: bytes, source_name: str = "<memory>") -> "FfArchive":
        return cls(data, source_name=source_name)

    @classmethod
    def from_file(cls, path: str | Path) -> "FfArchive":
        p = Path(path)
        return cls(p.read_bytes(), source_name=p.name)

    def names(self) -> list[str]:
        return [e.name for e in self.entries]

    def has(self, name: str) -> bool:
        return name.lower() in self._by_lower

    def entry(self, name: str) -> FfEntry:
        key = name.lower()
        if key not in self._by_lower:
            raise KeyError(f"{name!r} not found in {self.source_name}")
        return self._by_lower[key]

    def read_entry(self, name: str) -> bytes:
        e = self.entry(name)
        return self.data[e.offset : e.offset + e.size]

    def find(self, pattern: str) -> list[FfEntry]:
        pat = pattern.lower()
        return [e for e in self.entries if fnmatch.fnmatchcase(e.name.lower(), pat)]

    def extract_entry(self, name: str, out_dir: str | Path) -> Path:
        e = self.entry(name)
        safe_name = _safe_basename(e.name)
        dest_dir = Path(out_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / safe_name
        dest.write_bytes(self.data[e.offset : e.offset + e.size])
        return dest

    def extract_all(self, out_dir: str | Path, pattern: str | None = None) -> list[Path]:
        selected = self.find(pattern) if pattern else self.entries
        dest_dir = Path(out_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for e in selected:
            dest = dest_dir / _safe_basename(e.name)
            dest.write_bytes(self.data[e.offset : e.offset + e.size])
            written.append(dest)
        return written


def _safe_basename(name: str) -> str:
    if "\x00" in name or "/" in name or "\\" in name or name in ("", ".", ".."):
        raise ValueError(f"Unsafe archive entry name: {name!r}")
    return name


def _parse_table(data: bytes) -> list[FfEntry]:
    if len(data) < 4:
        raise ValueError("Data too small to be an .ff archive")
    count = struct.unpack_from("<I", data, 0)[0]
    table_end = 4 + FF_ENTRY_STRUCT.size * count
    if count < 1 or table_end > len(data):
        raise ValueError(f"Implausible .ff entry count {count} for {len(data)} bytes")
    raw = [FF_ENTRY_STRUCT.unpack_from(data, 4 + FF_ENTRY_STRUCT.size * i) for i in range(count)]
    entries: list[FfEntry] = []
    for i, (offset, raw_name) in enumerate(raw[:-1]):
        end = raw[i + 1][0]
        if not (table_end <= offset <= end <= len(data)):
            raise ValueError(f".ff entry {i} has invalid bounds {offset}..{end}")
        name = raw_name.split(b"\x00", 1)[0].decode("latin-1")
        entries.append(FfEntry(name=name, offset=offset, size=end - offset))
    sentinel_offset, sentinel_name = raw[-1]
    if sentinel_name.strip(b"\x00") or sentinel_offset != len(data):
        raise ValueError(
            f".ff sentinel mismatch: offset={sentinel_offset} vs size={len(data)}"
        )
    return entries


def pack_ff(entries: Mapping[str, bytes] | Sequence[tuple[str, bytes]]) -> bytes:
    """Pack named byte payloads into a valid Outwars `.FF` archive.

    Entries are sorted case-insensitively by ASCII name so `ff_open_entry`'s
    binary search locates every entry cleanly.
    """
    items = list(entries.items()) if isinstance(entries, Mapping) else list(entries)
    normalized: list[tuple[str, bytes, bytes]] = []
    seen: set[str] = set()
    for name, payload in items:
        safe = _safe_basename(name)
        encoded_name = safe.encode("latin-1")
        if len(encoded_name) > MAX_ENTRY_NAME_LEN:
            raise ValueError(f".ff entry name exceeds {MAX_ENTRY_NAME_LEN} bytes: {safe!r}")
        key = safe.lower()
        if key in seen:
            raise ValueError(f"Duplicate case-insensitive .ff entry: {safe!r}")
        seen.add(key)
        normalized.append((key, encoded_name, bytes(payload)))

    normalized.sort(key=lambda item: item[0].encode("latin-1"))
    count = len(normalized) + 1  # +1 for final sentinel
    offset = 4 + FF_ENTRY_STRUCT.size * count
    chunks = [struct.pack("<I", count)]
    for _, encoded_name, payload in normalized:
        chunks.append(FF_ENTRY_STRUCT.pack(offset, encoded_name.ljust(40, b"\x00")))
        offset += len(payload)
    # Sentinel entry
    chunks.append(FF_ENTRY_STRUCT.pack(offset, b"\x00" * 40))
    for _, _, payload in normalized:
        chunks.append(payload)
    return b"".join(chunks)
