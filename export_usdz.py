import bpy
import sys

bpy.ops.wm.read_factory_settings(use_empty=True)

try:
    bpy.ops.wm.usd_import(filepath="assets/original.usdz")
except Exception as e:
    print("Cannot import USDZ:", e)
    sys.exit(1)

# Find meshes
meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
if not meshes:
    print("No meshes found in USDZ")
    sys.exit(1)

# Export to OBJ
bpy.ops.wm.obj_export(
    filepath="assets/new_original.obj",
    export_selected_objects=False,
    export_uv=True,
    export_normals=True,
    export_materials=True,
    export_triangulated_mesh=True,
    path_mode='COPY' # This will copy the texture image to the same folder!
)
print("Exported successfully")
