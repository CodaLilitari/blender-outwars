# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender Outwars — GPL-3.0 Blender 4.2+ extension, core formats, audits, and MCP server.

Core format modules (`blender_outwars.core`) and standalone audits
(`blender_outwars.audits`) run in plain Python 3.11+ with NumPy and never
import `bpy` at package import time.
"""
from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["__version__", "register", "unregister"]


def register() -> None:
    """Register Blender operators, properties, and UI panels."""
    from . import addon

    addon.register()


def unregister() -> None:
    """Unregister Blender operators, properties, and UI panels."""
    from . import addon

    addon.unregister()
