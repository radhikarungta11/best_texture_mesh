import trimesh
import numpy as np
from PIL import Image

# create 2x2 image, top half red, bottom half blue
img = np.zeros((2, 2, 3), dtype=np.uint8)
img[0, :] = [255, 0, 0] # Top = RED
img[1, :] = [0, 0, 255] # Bottom = BLUE
Image.fromarray(img).save("test_tex.png")

# create cube
mesh = trimesh.creation.box()
# by default, trimesh box has UVs? Let's assign simple UVs.
# We will set v=0 for bottom vertices, v=1 for top vertices
# The box bounds are [-0.5, 0.5]
uvs = np.zeros((len(mesh.vertices), 2))
uvs[:, 0] = mesh.vertices[:, 0] + 0.5
uvs[:, 1] = mesh.vertices[:, 2] + 0.5 # z is up? or y is up? Let's use y.
uvs[:, 1] = mesh.vertices[:, 1] + 0.5 # y ranges 0 to 1

mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.open("test_tex.png").convert("RGB"))
mesh.visual = trimesh.visual.TextureVisuals(uv=uvs, material=mat)
mesh.export("test_cube.glb")
print("exported.")
