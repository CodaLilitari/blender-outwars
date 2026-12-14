# SPDX-License-Identifier: GPL-3.0-or-later
"""Backend detection for optional `owformats` Rust PyO3 wheel acceleration.

`owformats` is Apache-2.0 and may be bundled as a platform wheel in packaged
Blender extensions (`blender_manifest.toml` `wheels = [...]`). When absent,
`blender_outwars.core` uses its built-in pure-Python + NumPy implementation.
"""
from __future__ import annotations

import importlib
import platform
import sys
from typing import Any

import numpy as np

_OWFORMATS_MODULE: Any | None = None
_OWFORMATS_PROBED: bool = False


def get_owformats() -> Any | None:
    """Return the optional `owformats` PyO3 module if installed, else None."""
    global _OWFORMATS_MODULE, _OWFORMATS_PROBED
    if not _OWFORMATS_PROBED:
        _OWFORMATS_PROBED = True
        try:
            _OWFORMATS_MODULE = importlib.import_module("owformats")
        except ImportError:
            _OWFORMATS_MODULE = None
    return _OWFORMATS_MODULE


def backend_info() -> dict[str, Any]:
    """Describe active format backend and runtime environment."""
    mod = get_owformats()
    return {
        "active_backend": "owformats" if mod is not None else "python-numpy",
        "owformats_available": mod is not None,
        "owformats_version": getattr(mod, "__version__", None) if mod is not None else None,
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "numpy_version": np.__version__,
    }
