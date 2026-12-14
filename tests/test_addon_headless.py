# SPDX-License-Identifier: GPL-3.0-or-later
"""Headless verification of Blender 4.2+ extension addon registration and I/O via mock bpy."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np

from blender_outwars import addon
from blender_outwars.addon.dpc_io import export_blender_to_dpc, import_dpc_to_blender
from blender_outwars.addon.motion_io import (
    BLENDER_EULER_ORDER,
    blender_yxz_to_matrix,
    export_blender_action_to_mc,
    import_motion_to_blender,
)
from blender_outwars.core import (
    angles_to_rotation_matrix,
    parse_dpc,
    parse_mc,
    parse_tpc,
    write_dpc,
    write_mc,
    write_tpc,
)
from tests.test_core_formats import make_synthetic_motion, make_synthetic_rigged_dpc, make_synthetic_tpc


class _FakeCollectionList(list):
    def link(self, item):
        self.append(item)


class _FakePixels:
    def __init__(self, size: int):
        self._buf = np.zeros(size, dtype=np.float32)

    def foreach_set(self, data):
        arr = np.asarray(data, dtype=np.float32)
        self._buf[: len(arr)] = arr

    def foreach_get(self, out):
        out[:] = self._buf


class _FakeImage:
    def __init__(self, name: str, width: int, height: int):
        self.name = name
        self.size = (width, height)
        self.pixels = _FakePixels(width * height * 4)
        self.packed = False

    def pack(self):
        self.packed = True


class _FakeSocket:
    def __init__(self, default=(1.0, 1.0, 1.0, 1.0)):
        self.default_value = default


class _FakeNode:
    def __init__(self, kind: str, name: str):
        self.type = "BSDF_PRINCIPLED" if "Principled" in kind else "TEX_IMAGE"
        self.name = name
        self.image = None
        self.interpolation = "Linear"
        self.inputs = {
            "Base Color": _FakeSocket(),
            "Alpha": _FakeSocket(1.0),
            "Roughness": _FakeSocket(0.5),
            "Specular IOR Level": _FakeSocket(0.5),
        }
        self.outputs = {"Color": object(), "Alpha": object()}


class _FakeNodeList(list):
    def get(self, name):
        return next((n for n in self if n.name == name), None)

    def new(self, kind):
        n = _FakeNode(kind, "Principled BSDF" if "Principled" in kind else kind)
        self.append(n)
        return n


class _FakeMaterial(dict):
    def __init__(self, name: str):
        super().__init__()
        self.name = name
        self.use_nodes = False
        self.node_tree = types.SimpleNamespace(
            nodes=_FakeNodeList(),
            links=types.SimpleNamespace(new=lambda a, b: None),
        )


class _FakeUvData:
    def __init__(self):
        self.uv = (0.0, 0.0)


class _FakeUvLayer:
    def __init__(self, name: str, count: int):
        self.name = name
        self.data = [_FakeUvData() for _ in range(count)]


class _FakeUvLayers:
    def __init__(self, mesh):
        self._mesh = mesh
        self.active = None
        self._layers = []

    def new(self, name="UVMap"):
        total_loops = sum(len(p.vertices) for p in self._mesh.polygons)
        layer = _FakeUvLayer(name, total_loops)
        self._layers.append(layer)
        self.active = layer
        return layer


class _FakeMesh:
    def __init__(self, name: str):
        self.name = name
        self.vertices = []
        self.polygons = []
        self.materials = []
        self.uv_layers = _FakeUvLayers(self)

    def from_pydata(self, verts, _edges, faces):
        self.vertices = [types.SimpleNamespace(co=v) for v in verts]
        loop_cursor = 0
        self.polygons = []
        for f in faces:
            lids = list(range(loop_cursor, loop_cursor + len(f)))
            loop_cursor += len(f)
            self.polygons.append(
                types.SimpleNamespace(
                    vertices=list(f),
                    loop_indices=lids,
                    material_index=0,
                    use_smooth=False,
                )
            )

    def update(self):
        pass


class _FakeObject(dict):
    def __init__(self, name: str, data):
        super().__init__()
        self.name = name
        self.data = data
        self.parent = None
        self.matrix_world = np.eye(4)
        self.animation_data = None
        if isinstance(data, _FakeMesh):
            self.type = "MESH"
        elif isinstance(data, _FakeArmature):
            self.type = "ARMATURE"
            self.pose = types.SimpleNamespace(bones={})
        else:
            self.type = "EMPTY"

    def animation_data_create(self):
        self.animation_data = types.SimpleNamespace(action=None)


class _FakePoseBone:
    def __init__(self, name: str):
        self.name = name
        self.rotation_mode = "XYZ"
        self.location = (0.0, 0.0, 0.0)
        self.rotation_euler = (0.0, 0.0, 0.0)
        self.keys: dict[tuple[str, int], tuple[float, ...]] = {}

    def keyframe_insert(self, data_path: str, frame: int):
        val = self.location if data_path == "location" else self.rotation_euler
        self.keys[(data_path, frame)] = tuple(val)


class _FakeEditBone(dict):
    def __init__(self, name: str):
        super().__init__()
        self.name = name
        self.parent = None
        self.head = (0.0, 0.0, 0.0)
        self.tail = (0.0, 0.25, 0.0)
        self.roll = 0.0


class _FakeEditBones(list):
    def __init__(self, arm):
        super().__init__()
        self._arm = arm

    def new(self, name: str):
        eb = _FakeEditBone(name)
        self.append(eb)
        return eb


class _FakeArmature:
    def __init__(self, name: str):
        self.name = name
        self.edit_bones = _FakeEditBones(self)


class _FakeText:
    def __init__(self, name: str):
        self.name = name
        self.body = ""

    def clear(self):
        self.body = ""

    def write(self, text: str):
        self.body += text


class _FakeStore:
    def __init__(self, factory):
        self._factory = factory
        self._items = {}

    def new(self, *args, **kwargs):
        obj = self._factory(*args, **kwargs)
        self._items[obj.name] = obj
        return obj

    def get(self, name):
        return self._items.get(name)


def make_fake_bpy():
    """Create a minimal in-memory `bpy` mock covering operators, UI, meshes, and armatures."""
    fake_bpy = types.ModuleType("bpy")
    registered = []
    menus_import = []
    menus_export = []

    class _Base:
        def report(self, _lvl, _msg):
            pass

    class _Scene:
        pass

    fake_bpy.types = types.SimpleNamespace(
        PropertyGroup=_Base,
        Operator=_Base,
        Panel=_Base,
        Scene=_Scene,
        TOPBAR_MT_file_import=menus_import,
        TOPBAR_MT_file_export=menus_export,
    )
    fake_bpy.props = types.SimpleNamespace(
        FloatProperty=lambda **kw: kw,
        EnumProperty=lambda **kw: kw,
        StringProperty=lambda **kw: kw,
        BoolProperty=lambda **kw: kw,
        IntProperty=lambda **kw: kw,
        PointerProperty=lambda **kw: kw,
    )
    fake_bpy.utils = types.SimpleNamespace(
        register_class=lambda cls: registered.append(cls),
        unregister_class=lambda cls: registered.remove(cls),
    )

    col_store = _FakeStore(lambda name: types.SimpleNamespace(name=name, objects=_FakeCollectionList(), children=_FakeCollectionList()))
    obj_store = _FakeStore(lambda name, data: _FakeObject(name, data))
    mesh_store = _FakeStore(lambda name: _FakeMesh(name))
    mat_store = _FakeStore(lambda name: _FakeMaterial(name))
    img_store = _FakeStore(lambda name, width, height, alpha=True: _FakeImage(name, width, height))
    arm_store = _FakeStore(lambda name: _FakeArmature(name))
    act_store = _FakeStore(lambda name: types.SimpleNamespace(name=name))
    txt_store = _FakeStore(lambda name: _FakeText(name))

    fake_bpy.data = types.SimpleNamespace(
        collections=col_store,
        objects=obj_store,
        meshes=mesh_store,
        materials=mat_store,
        images=img_store,
        armatures=arm_store,
        actions=act_store,
        texts=txt_store,
    )

    root_col = col_store.new("Scene Collection")
    scene_state = {"frame": 1, "active": None}

    def set_frame(f):
        scene_state["frame"] = f
        active = scene_state["active"]
        if active is not None and active.type == "ARMATURE":
            for pb in active.pose.bones.values():
                if ("location", f) in pb.keys:
                    pb.location = pb.keys[("location", f)]
                if ("rotation_euler", f) in pb.keys:
                    pb.rotation_euler = pb.keys[("rotation_euler", f)]

    def mode_set(mode="OBJECT"):
        active = scene_state["active"]
        if mode == "POSE" and active is not None and active.type == "ARMATURE":
            for eb in active.data.edit_bones:
                if eb.name not in active.pose.bones:
                    active.pose.bones[eb.name] = _FakePoseBone(eb.name)
            # Make pose.bones iterable via `.values()` and subscriptable AND iterable over PoseBones like Blender!
            class _PoseBoneMap(dict):
                def __iter__(self):
                    return iter(self.values())
            active.pose.bones = _PoseBoneMap(active.pose.bones)

    fake_bpy.ops = types.SimpleNamespace(object=types.SimpleNamespace(mode_set=mode_set))

    class _ViewLayer:
        def __init__(self):
            self.objects = self

        @property
        def active(self):
            return scene_state["active"]

        @active.setter
        def active(self, val):
            scene_state["active"] = val

    class _SceneObj:
        def __init__(self):
            self.collection = root_col
            self.frame_start = 1
            self.frame_end = 6
            self.frame_current = 1

        @property
        def objects(self):
            out = list(root_col.objects)
            for child in root_col.children:
                out.extend(child.objects)
            return out

        def frame_set(self, f):
            self.frame_current = f
            set_frame(f)

    context = types.SimpleNamespace(
        scene=_SceneObj(),
        view_layer=_ViewLayer(),
        selected_objects=[],
        active_object=None,
    )
    return fake_bpy, context, registered, menus_import, menus_export


class TestAddonHeadless(unittest.TestCase):
    def test_core_and_audits_do_not_require_bpy(self) -> None:
        self.assertNotIn("bpy", sys.modules)

    def test_blender_yxz_euler_matches_outwars_matrix(self) -> None:
        import math

        rad = (2.0 * math.pi) / 4096.0
        for ax, ay, az in ((500, 700, 900), (-1024, 333, 1500), (0, 2047, -512)):
            r_ow = angles_to_rotation_matrix(ax, ay, az)
            r_bl = blender_yxz_to_matrix(-ax * rad, -ay * rad, -az * rad)
            err = float(np.linalg.norm(r_ow - r_bl))
            self.assertLess(err, 1e-14, f"Euler mismatch for {(ax, ay, az)}: {err}")

    def test_register_unregister_and_scene_roundtrip_with_mock_bpy(self) -> None:
        fake_bpy, context, registered, m_imp, m_exp = make_fake_bpy()
        addon.register(bpy_module=fake_bpy)
        self.assertEqual(len(registered), 9)
        self.assertEqual(len(m_imp), 1)
        self.assertEqual(len(m_exp), 1)
        self.assertTrue(hasattr(fake_bpy.types.Scene, "outwars"))

        # Inject fake bpy into sys.modules for import/export helper tests
        old_bpy = sys.modules.get("bpy")
        sys.modules["bpy"] = fake_bpy
        try:
            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                dpc_in = tdp / "rig.dpc"
                tpc_in = tdp / "rig.tpc"
                mc_in = tdp / "walk.mc"
                dpc_in.write_bytes(write_dpc(make_synthetic_rigged_dpc()))
                tpc_in.write_bytes(write_tpc(make_synthetic_tpc()))
                orig_motion = make_synthetic_motion(6)
                mc_in.write_bytes(write_mc(orig_motion))

                imp = import_dpc_to_blender(context, dpc_in)
                self.assertEqual(imp["mesh_objects"], 2)
                self.assertEqual(imp["textures"], 1)

                dpc_out = tdp / "exported.dpc"
                exp = export_blender_to_dpc(context, dpc_out)
                self.assertEqual(exp["meshes"], 2)
                self.assertEqual(exp["textures"], 1)
                dpc_rt = parse_dpc(dpc_out.read_bytes())
                tpc_rt = parse_tpc(Path(exp["tpc_path"]).read_bytes())
                self.assertEqual(len(dpc_rt.meshes()), 2)
                self.assertEqual(len(tpc_rt.textures), 1)

                m_imp_res = import_motion_to_blender(context, mc_in, dpc_in)
                self.assertEqual(m_imp_res["bones"], 2)
                self.assertEqual(m_imp_res["frames"], 6)
                self.assertEqual(m_imp_res["euler_order"], BLENDER_EULER_ORDER)

                arm_obj = context.view_layer.objects.active
                # Verify pose bones use YXZ and edit bones stay axis-aligned +Y with roll=0
                for pb in arm_obj.pose.bones:
                    self.assertEqual(pb.rotation_mode, "YXZ")
                for eb in arm_obj.data.edit_bones:
                    self.assertAlmostEqual(eb.head[0], eb.tail[0], places=6)
                    self.assertAlmostEqual(eb.head[2], eb.tail[2], places=6)
                    self.assertGreater(eb.tail[1], eb.head[1])
                    self.assertEqual(eb.roll, 0.0)

                mc_out = tdp / "exported.mc"
                m_exp_res = export_blender_action_to_mc(
                    context, arm_obj, mc_out, frame_start=1, frame_end=6
                )
                self.assertEqual(m_exp_res["frames"], 6)
                rt_motion = parse_mc(mc_out.read_bytes())
                for f in range(6):
                    self.assertEqual(rt_motion.root_position(f), orig_motion.root_position(f))
                    for b in (1, 2):
                        np.testing.assert_array_equal(rt_motion.frames[f, b], orig_motion.frames[f, b])
        finally:
            if old_bpy is None:
                sys.modules.pop("bpy", None)
            else:
                sys.modules["bpy"] = old_bpy
            addon.unregister(bpy_module=fake_bpy)
            self.assertEqual(len(registered), 0)
            self.assertEqual(len(m_imp), 0)
            self.assertEqual(len(m_exp), 0)


if __name__ == "__main__":
    unittest.main()
