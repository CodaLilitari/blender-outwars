# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 4.2+ extension add-on registration."""
from __future__ import annotations

from typing import Any

from .ui import build_blender_classes

_REGISTERED_CLASSES: list[type] = []


def _menu_func_import(self: Any, context: Any) -> None:
    self.layout.operator("outwars.import_dpc", text="Outwars Model (.dpc)")
    self.layout.operator("outwars.import_motion", text="Outwars Motion (.mc / motion.ff)")


def _menu_func_export(self: Any, context: Any) -> None:
    self.layout.operator("outwars.export_dpc", text="Outwars Model (.dpc)")
    self.layout.operator("outwars.export_motion", text="Outwars Motion (.mc)")


def register(bpy_module: Any | None = None) -> None:
    """Register all Blender classes, scene properties, and File Import/Export menu entries."""
    global _REGISTERED_CLASSES
    if bpy_module is None:
        try:
            import bpy as bpy_module  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Blender `bpy` is not available; register() must run inside Blender."
            ) from exc

    classes = build_blender_classes(bpy_module)
    for cls in classes:
        bpy_module.utils.register_class(cls)
    bpy_module.types.Scene.outwars = bpy_module.props.PointerProperty(type=classes[0])
    bpy_module.types.TOPBAR_MT_file_import.append(_menu_func_import)
    bpy_module.types.TOPBAR_MT_file_export.append(_menu_func_export)
    _REGISTERED_CLASSES = classes


def unregister(bpy_module: Any | None = None) -> None:
    """Unregister all Blender classes, scene properties, and menu entries."""
    global _REGISTERED_CLASSES
    if bpy_module is None:
        try:
            import bpy as bpy_module  # type: ignore
        except ImportError:
            _REGISTERED_CLASSES = []
            return

    if hasattr(bpy_module.types, "TOPBAR_MT_file_export"):
        bpy_module.types.TOPBAR_MT_file_export.remove(_menu_func_export)
    if hasattr(bpy_module.types, "TOPBAR_MT_file_import"):
        bpy_module.types.TOPBAR_MT_file_import.remove(_menu_func_import)
    if hasattr(bpy_module.types.Scene, "outwars"):
        del bpy_module.types.Scene.outwars
    for cls in reversed(_REGISTERED_CLASSES):
        bpy_module.utils.unregister_class(cls)
    _REGISTERED_CLASSES = []
