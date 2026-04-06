"""
blender_unwrap.py  —  run inside Blender headlessly
─────────────────────────────────────────────────────
Usage (called by pipeline.py via subprocess):
  /Applications/Blender.app/Contents/MacOS/Blender \
      --background --python blender_unwrap.py \
      -- <input_obj> <output_obj> <target_faces>

Steps:
  1. Import the input OBJ
  2. Apply Decimate modifier to reach ~<target_faces> faces
  3. Smart UV Project  (angle-based part decomposition, identical concept to PartUV)
  4. Pack UV islands with margin
  5. Export OBJ with UV coordinates
"""

import bpy
import sys
import os
import math

def main():
    # ── parse arguments after "--" ────────────────────────────────────────────
    argv = sys.argv
    try:
        sep = argv.index("--")
        args = argv[sep + 1:]
    except ValueError:
        print("[blender_unwrap] ERROR: no arguments after '--'")
        sys.exit(1)

    if len(args) < 3:
        print("[blender_unwrap] Usage: -- <input_obj> <output_obj> <target_faces>")
        sys.exit(1)

    input_obj   = args[0]
    output_obj  = args[1]
    target_faces = int(args[2])

    print(f"[blender_unwrap] Input:  {input_obj}")
    print(f"[blender_unwrap] Output: {output_obj}")
    print(f"[blender_unwrap] Target faces: {target_faces}")

    # ── 1. Fresh empty scene ─────────────────────────────────────────────────
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    # ── 2. Import OBJ ────────────────────────────────────────────────────────
    # Blender 4+ uses the new OBJ importer
    try:
        bpy.ops.wm.obj_import(filepath=input_obj)
    except AttributeError:
        bpy.ops.import_scene.obj(filepath=input_obj)

    imported = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    if not imported:
        print("[blender_unwrap] ERROR: no mesh objects imported")
        sys.exit(1)

    # Join all meshes if multiple were imported
    bpy.ops.object.select_all(action='DESELECT')
    for o in imported:
        o.select_set(True)
    bpy.context.view_layer.objects.active = imported[0]
    if len(imported) > 1:
        bpy.ops.object.join()

    mesh_obj = bpy.context.view_layer.objects.active
    mesh_obj.select_set(True)

    current_faces = len(mesh_obj.data.polygons)
    print(f"[blender_unwrap] Original face count: {current_faces:,}")

    # ── 3. Decimate ──────────────────────────────────────────────────────────
    if current_faces > target_faces:
        ratio = target_faces / current_faces
        ratio = max(0.01, min(0.99, ratio))
        print(f"[blender_unwrap] Decimating — ratio={ratio:.4f} …")
        mod = mesh_obj.modifiers.new(name="Decimate", type='DECIMATE')
        mod.decimate_type = 'COLLAPSE'
        mod.ratio = ratio
        # Apply modifier
        bpy.ops.object.modifier_apply(modifier=mod.name)
        print(f"[blender_unwrap] After decimate: {len(mesh_obj.data.polygons):,} faces")
    else:
        print("[blender_unwrap] No decimation needed.")

    # ── 4. UV Unwrap — Smart UV Project ─────────────────────────────────────
    # Smart UV Project decomposes the mesh into angular chart regions (like PartUV)
    # and unwraps each part with minimal distortion.
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')

    # Remove any existing UV maps
    bpy.ops.object.mode_set(mode='OBJECT')
    while mesh_obj.data.uv_layers:
        mesh_obj.data.uv_layers.remove(mesh_obj.data.uv_layers[0])
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')

    # Smart UV Project — angle_limit controls how many parts the mesh is split into
    bpy.ops.uv.smart_project(
        angle_limit=math.radians(89),
        island_margin=0.001,
        area_weight=0.0,
        correct_aspect=True,
        scale_to_bounds=True,
    )

    # ── 5. Pack UV islands tightly ───────────────────────────────────────────
    bpy.ops.uv.pack_islands(margin=0.002)

    bpy.ops.object.mode_set(mode='OBJECT')
    print("[blender_unwrap] UV unwrap + pack done.")

    # ── 6. Export OBJ with UVs ───────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(output_obj)), exist_ok=True)
    bpy.ops.object.select_all(action='DESELECT')
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj

    try:
        # Blender 4+
        bpy.ops.wm.obj_export(
            filepath=output_obj,
            export_selected_objects=True,
            export_uv=True,
            export_normals=True,
            export_materials=False,
            export_triangulated_mesh=True,
        )
    except AttributeError:
        # Blender 3.x fallback
        bpy.ops.export_scene.obj(
            filepath=output_obj,
            use_selection=True,
            use_uvs=True,
            use_normals=True,
            use_materials=False,
            use_triangles=True,
        )

    print(f"[blender_unwrap] Exported: {output_obj}")


if __name__ == "__main__":
    main()
