# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 4.2+ operators, scene settings, menus, and 3D View UI panels."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..audits import audit_dpc_file, audit_motion_file, audit_tpc_file
from ..core.backend import backend_info
from ..core.dpc import parse_dpc
from ..core.gltf import export_gltf
from ..core.tpc import parse_tpc
from .dpc_io import export_blender_to_dpc, find_paired_tpc, import_dpc_to_blender
from .motion_io import export_blender_action_to_mc, import_motion_to_blender


def _write_text_datablock(bpy: Any, name: str, content: str) -> Any:
    txt = bpy.data.texts.get(name) or bpy.data.texts.new(name)
    txt.clear()
    txt.write(content)
    return txt


def build_blender_classes(bpy: Any) -> list[type]:
    """Construct Blender operator, property, and panel classes bound to `bpy`."""
    try:
        from bpy_extras.io_utils import ExportHelper, ImportHelper  # type: ignore
    except ImportError:
        class ImportHelper:  # type: ignore[no-redef]
            filepath: str = ""

        class ExportHelper:  # type: ignore[no-redef]
            filepath: str = ""

    class OutwarsSceneSettings(bpy.types.PropertyGroup):
        unit_scale: bpy.props.FloatProperty(
            name="Unit Scale",
            description="Scale applied when importing/exporting Outwars coordinates",
            default=1.0 / 32.0,
            min=0.0001,
            max=100.0,
        )
        audit_target: bpy.props.EnumProperty(
            name="Audit Target",
            items=[
                ("retail_env", "Retail Environment", "Outwars 1998 level/structure budget"),
                ("retail_unit", "Retail Unit", "Outwars 1998 unit/marine budget"),
                ("enhanced", "Enhanced Renderer", "OpenOutwars Enhanced Renderer (structural checks only)"),
            ],
            default="retail_env",
        )
        audit_dpc_path: bpy.props.StringProperty(
            name="DPC File",
            subtype="FILE_PATH",
            default="",
        )
        audit_tpc_path: bpy.props.StringProperty(
            name="TPC File (optional)",
            subtype="FILE_PATH",
            default="",
        )
        audit_mc_path: bpy.props.StringProperty(
            name="MC / motion.ff (optional)",
            subtype="FILE_PATH",
            default="",
        )
        audit_mc_entry: bpy.props.StringProperty(
            name="FF Entry",
            description="Entry name inside motion.ff (e.g. mwalk1.mc)",
            default="",
        )
        last_audit_status: bpy.props.StringProperty(
            name="Last Status",
            default="not run",
        )

    class OUTWARS_OT_import_dpc(bpy.types.Operator, ImportHelper):
        bl_idname = "outwars.import_dpc"
        bl_label = "Import Outwars .DPC"
        bl_description = "Import an Outwars .DPC model/level and paired .TPC textures"
        bl_options = {"REGISTER", "UNDO"}

        filename_ext = ".dpc"
        filter_glob: bpy.props.StringProperty(default="*.dpc;*.DPC", options={"HIDDEN"})
        inside_zones: bpy.props.BoolProperty(name="Inside Zones", default=True)

        def execute(self, context: Any) -> set[str]:
            settings = getattr(context.scene, "outwars", None)
            scale = settings.unit_scale if settings else 1.0 / 32.0
            try:
                res = import_dpc_to_blender(
                    context,
                    self.filepath,
                    unit_scale=scale,
                    inside_zones=self.inside_zones,
                )
            except Exception as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            self.report(
                {"INFO"},
                f"Imported {res['mesh_objects']} mesh(es), {res['faces']} faces, {res['textures']} texture(s)",
            )
            return {"FINISHED"}

    class OUTWARS_OT_export_dpc(bpy.types.Operator, ExportHelper):
        bl_idname = "outwars.export_dpc"
        bl_label = "Export Outwars .DPC"
        bl_description = "Export Blender meshes to Outwars .DPC + .TPC"
        bl_options = {"REGISTER"}

        filename_ext = ".dpc"
        filter_glob: bpy.props.StringProperty(default="*.dpc", options={"HIDDEN"})
        selected_only: bpy.props.BoolProperty(name="Selected Only", default=False)
        special_id: bpy.props.IntProperty(name="Special ID", default=1000, min=0, max=65535)

        def execute(self, context: Any) -> set[str]:
            settings = getattr(context.scene, "outwars", None)
            scale = settings.unit_scale if settings else 1.0 / 32.0
            try:
                res = export_blender_to_dpc(
                    context,
                    self.filepath,
                    unit_scale=scale,
                    special_id=self.special_id,
                    selected_only=self.selected_only,
                )
            except Exception as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            self.report(
                {"INFO"},
                f"Exported {res['meshes']} mesh(es), {res['polygons']} polys, {res['textures']} texture(s)",
            )
            return {"FINISHED"}

    class OUTWARS_OT_import_motion(bpy.types.Operator, ImportHelper):
        bl_idname = "outwars.import_motion"
        bl_label = "Import Outwars .MC / motion.ff"
        bl_description = "Import an Outwars .MC animation onto a marine .DPC skeleton"
        bl_options = {"REGISTER", "UNDO"}

        filename_ext = ".mc"
        filter_glob: bpy.props.StringProperty(default="*.mc;*.MC;*.ff;*.FF", options={"HIDDEN"})
        dpc_filepath: bpy.props.StringProperty(name="Skeleton .DPC", subtype="FILE_PATH", default="")
        entry_name: bpy.props.StringProperty(name="motion.ff Entry", default="")

        def execute(self, context: Any) -> set[str]:
            settings = getattr(context.scene, "outwars", None)
            scale = settings.unit_scale if settings else 1.0 / 32.0
            dpc_path = self.dpc_filepath or (settings.audit_dpc_path if settings else "")
            try:
                res = import_motion_to_blender(
                    context,
                    self.filepath,
                    dpc_path,
                    entry_name=self.entry_name or None,
                    unit_scale=scale,
                )
            except Exception as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            self.report({"INFO"}, f"Imported {res['frames']} frames onto {res['bones']} bones ({res['action']})")
            return {"FINISHED"}

    class OUTWARS_OT_export_motion(bpy.types.Operator, ExportHelper):
        bl_idname = "outwars.export_motion"
        bl_label = "Export Outwars .MC"
        bl_description = "Export active Armature animation to an Outwars .MC file"
        bl_options = {"REGISTER"}

        filename_ext = ".mc"
        filter_glob: bpy.props.StringProperty(default="*.mc", options={"HIDDEN"})

        def execute(self, context: Any) -> set[str]:
            try:
                res = export_blender_action_to_mc(
                    context,
                    context.active_object,
                    self.filepath,
                )
            except Exception as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            self.report({"INFO"}, f"Exported {res['frames']} frames ({res['bytes']} bytes)")
            return {"FINISHED"}

    class OUTWARS_OT_export_gltf(bpy.types.Operator, ExportHelper):
        bl_idname = "outwars.export_gltf"
        bl_label = "Convert .DPC to glTF 2.0 (Enhanced Renderer)"
        bl_description = "Convert a native .DPC + .TPC directly to .glb/.gltf for OpenOutwars Enhanced Renderer"
        bl_options = {"REGISTER"}

        filename_ext = ".glb"
        filter_glob: bpy.props.StringProperty(default="*.glb;*.gltf", options={"HIDDEN"})

        def execute(self, context: Any) -> set[str]:
            settings = getattr(context.scene, "outwars", None)
            if not settings or not settings.audit_dpc_path:
                self.report({"ERROR"}, "Set DPC File in the Outwars panel first")
                return {"CANCELLED"}
            dp = Path(settings.audit_dpc_path)
            tp = Path(settings.audit_tpc_path) if settings.audit_tpc_path else find_paired_tpc(dp)
            try:
                dpc = parse_dpc(dp.read_bytes())
                tpc = parse_tpc(tp.read_bytes()) if tp and tp.is_file() else None
                res = export_gltf(
                    dpc,
                    self.filepath,
                    tpc=tpc,
                    unit_scale=settings.unit_scale,
                    source_name=dp.name,
                )
            except Exception as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            self.report(
                {"INFO"},
                f"Wrote {res['format'].upper()} ({res['triangles']} tris, {res['textures']} tex)",
            )
            return {"FINISHED"}

    class OUTWARS_OT_audit_file(bpy.types.Operator):
        bl_idname = "outwars.audit_file"
        bl_label = "Run Outwars Audits"
        bl_description = "Run standalone Python/NumPy audits on configured .DPC/.TPC/.MC files"
        bl_options = {"REGISTER"}

        def execute(self, context: Any) -> set[str]:
            settings = context.scene.outwars
            reports: dict[str, Any] = {}
            try:
                if settings.audit_dpc_path:
                    tp = settings.audit_tpc_path or None
                    reports["dpc"] = audit_dpc_file(
                        settings.audit_dpc_path,
                        tpc_path=tp,
                        target=settings.audit_target,
                    )
                if settings.audit_tpc_path:
                    reports["tpc"] = audit_tpc_file(
                        settings.audit_tpc_path,
                        dpc_path=settings.audit_dpc_path or None,
                    )
                if settings.audit_mc_path:
                    reports["motion"] = audit_motion_file(
                        settings.audit_mc_path,
                        dpc_path=settings.audit_dpc_path or None,
                        entry_name=settings.audit_mc_entry or None,
                    )
            except Exception as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}

            if not reports:
                self.report({"WARNING"}, "Specify at least one .DPC, .TPC, or .MC file to audit")
                return {"CANCELLED"}

            summary_parts = [f"{k}={v['status']}" for k, v in reports.items()]
            settings.last_audit_status = ", ".join(summary_parts)
            _write_text_datablock(bpy, "OutwarsAuditReport.json", json.dumps(reports, indent=2) + "\n")
            self.report({"INFO"}, f"Audit complete: {settings.last_audit_status} (see OutwarsAuditReport.json)")
            return {"FINISHED"}

    class OUTWARS_PT_io_panel(bpy.types.Panel):
        bl_label = "Outwars Models & Motions"
        bl_idname = "OUTWARS_PT_io_panel"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Outwars"

        def draw(self, context: Any) -> None:
            layout = self.layout
            settings = context.scene.outwars
            info = backend_info()
            layout.label(text=f"Backend: {info['active_backend']}")
            layout.prop(settings, "unit_scale")
            col = layout.column(align=True)
            col.operator("outwars.import_dpc", text="Import .DPC + .TPC")
            col.operator("outwars.export_dpc", text="Export .DPC + .TPC")
            col.separator()
            col.operator("outwars.import_motion", text="Import .MC / motion.ff")
            col.operator("outwars.export_motion", text="Export .MC Action")
            col.separator()
            col.operator("outwars.export_gltf", text="Export glTF 2.0 (Enhanced)")

    class OUTWARS_PT_audit_panel(bpy.types.Panel):
        bl_label = "Outwars Audits"
        bl_idname = "OUTWARS_PT_audit_panel"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Outwars"

        def draw(self, context: Any) -> None:
            layout = self.layout
            settings = context.scene.outwars
            layout.prop(settings, "audit_target")
            layout.prop(settings, "audit_dpc_path")
            layout.prop(settings, "audit_tpc_path")
            layout.prop(settings, "audit_mc_path")
            layout.prop(settings, "audit_mc_entry")
            layout.operator("outwars.audit_file", text="Run Standalone Audits")
            layout.label(text=f"Status: {settings.last_audit_status}")

    return [
        OutwarsSceneSettings,
        OUTWARS_OT_import_dpc,
        OUTWARS_OT_export_dpc,
        OUTWARS_OT_import_motion,
        OUTWARS_OT_export_motion,
        OUTWARS_OT_export_gltf,
        OUTWARS_OT_audit_file,
        OUTWARS_PT_io_panel,
        OUTWARS_PT_audit_panel,
    ]
