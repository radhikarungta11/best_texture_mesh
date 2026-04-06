import trimesh
import numpy as np
from PIL import Image

mesh = trimesh.load("assets/original.obj", process=False)
tex = Image.open("assets/original.png").convert("RGB")
# create a simple rendering mapping UVs to colors directly
colors = np.zeros((len(mesh.vertices), 3), dtype=np.uint8)

# we must parse original.obj to get UVs reliably since mtllib is missing
def load_obj_with_uvs(obj_path):
    positions, texcoords = [], []
    face_v_idx, face_vt_idx = [], []
    with open(obj_path, "r") as fh:
        for line in fh:
            parts = line.split()
            if not parts: continue
            tok = parts[0]
            if tok == "v": positions.append([float(x) for x in parts[1:4]])
            elif tok == "vt": texcoords.append([float(x) for x in parts[1:3]])
            elif tok == "f":
                vi, vti = [], []
                for token in parts[1:]:
                    idxs = token.split("/")
                    vi.append(int(idxs[0]) - 1)
                    vti.append(int(idxs[1]) - 1 if len(idxs) > 1 and idxs[1] else 0)
                for k in range(1, len(vi) - 1):
                    face_v_idx.append([vi[0], vi[k], vi[k+1]])
                    face_vt_idx.append([vti[0], vti[k], vti[k+1]])
    return np.array(positions), np.array(texcoords), np.array(face_v_idx), np.array(face_vt_idx)

pos, uv, fv, fvt = load_obj_with_uvs("assets/original.obj")

# get one UV per vertex (approximate)
vert_uvs = np.zeros((len(pos), 2))
for i in range(len(fv)):
    for j in range(3):
        vert_uvs[fv[i][j]] = uv[fvt[i][j]]

tex_arr = np.array(tex)
h, w = tex_arr.shape[:2]

# Map UVs to tex without flip (as in original pipeline before my fix)
fx = np.clip(vert_uvs[:, 0] * w, 0, w - 1).astype(int)
fy = np.clip(vert_uvs[:, 1] * h, 0, h - 1).astype(int) # note: V=0 -> fy=0 -> Top of image
colors = tex_arr[fy, fx]

mesh.visual.vertex_colors = colors
scene = trimesh.Scene(mesh)
try:
    png = scene.save_image(resolution=(800, 800), visible=True)
    with open("render_unflipped.png", "wb") as f:
        f.write(png)
    print("Saved render_unflipped.png")
except Exception as e:
    print("Cannot render:", e)

# Now with flip
fy_flipped = np.clip((1.0 - vert_uvs[:, 1]) * h, 0, h - 1).astype(int)
colors_flipped = tex_arr[fy_flipped, fx]
mesh.visual.vertex_colors = colors_flipped
scene = trimesh.Scene(mesh)
try:
    png = scene.save_image(resolution=(800, 800), visible=True)
    with open("render_flipped.png", "wb") as f:
        f.write(png)
    print("Saved render_flipped.png")
except Exception as e:
    print("Cannot render:", e)

