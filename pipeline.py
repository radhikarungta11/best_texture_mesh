#!/usr/bin/env python3
"""
3D Mesh Optimization Pipeline
══════════════════════════════════════════════════════════════════
Step 1 → Load original OBJ + UV coords + texture (original.png)
Step 2 → Decimate + UV-unwrap via Blender 5 (Smart UV Project / ABF)
Step 3 → Bake texture from original UV space → new UV space
Step 4 → Export optimised GLB (geometry + baked texture)
Step 5 → Export original preview GLB for comparison

Run:
  python3 pipeline.py
  python3 pipeline.py --faces 2500 --tex-size 2048
══════════════════════════════════════════════════════════════════
"""

import os
import sys
import json
import time
import argparse
import subprocess
import tempfile
import numpy as np
from PIL import Image
import trimesh
from scipy.spatial import cKDTree
from scipy.ndimage import binary_dilation, uniform_filter

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT_DIR   = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")
OUTPUT_DIR = os.path.join(ROOT_DIR, "output")

ORIGINAL_OBJ     = os.path.join(ASSETS_DIR, "original.obj")
ORIGINAL_TEXTURE = os.path.join(ASSETS_DIR, "original.png")
BLENDER_SCRIPT   = os.path.join(ROOT_DIR, "blender_unwrap.py")
BLENDER_BIN      = "/Applications/Blender.app/Contents/MacOS/Blender"


# ── Logging ────────────────────────────────────────────────────────────────────
def log(step, msg, progress=None):
    payload = {"step": step, "msg": msg}
    if progress is not None:
        payload["progress"] = progress
    print(json.dumps(payload), flush=True)


# ══════════════════════════════════════════════════════════════════
# Step 1 — Load original OBJ (geometry + UV coords)
# ══════════════════════════════════════════════════════════════════

def load_obj_with_uvs(obj_path):
    """
    Parse the OBJ manually so we always get correct UV coordinates,
    even when the .mtl file is missing.

    The original.obj uses format  f v/vt/vn  — every vertex has its own
    unique UV index.  We expand to a flat (vertex-per-corner) layout so
    that orig_verts[i] ↔ orig_uvs[i] for every i.

    Returns
    -------
    mesh   : trimesh.Trimesh  (expanded vertices + faces, no UVs stored)
    uvs    : np.ndarray (N, 2)  UV coordinates aligned to mesh.vertices
    """
    log(1, f"Loading original OBJ: {os.path.basename(obj_path)}")

    positions, texcoords = [], []
    face_v_idx, face_vt_idx = [], []

    with open(obj_path, "r") as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            tok = parts[0]
            if tok == "v":
                positions.append([float(x) for x in parts[1:4]])
            elif tok == "vt":
                texcoords.append([float(x) for x in parts[1:3]])
            elif tok == "f":
                vi, vti = [], []
                for token in parts[1:]:
                    idxs = token.split("/")
                    vi.append(int(idxs[0]) - 1)
                    vti.append(int(idxs[1]) - 1 if len(idxs) > 1 and idxs[1] else 0)
                # Triangulate fan
                for k in range(1, len(vi) - 1):
                    face_v_idx.append([vi[0],  vi[k],  vi[k + 1]])
                    face_vt_idx.append([vti[0], vti[k], vti[k + 1]])

    if not texcoords:
        raise RuntimeError(f"No UV coordinates (vt lines) found in {obj_path}")

    positions  = np.array(positions,  dtype=np.float32)
    texcoords  = np.array(texcoords,  dtype=np.float32)
    face_v_idx = np.array(face_v_idx,  dtype=np.int32)
    face_vt_idx= np.array(face_vt_idx, dtype=np.int32)

    # Expand: each face corner gets its own row → verts[i] ↔ uvs[i]
    key_to_row = {}
    exp_verts, exp_uvs, exp_faces = [], [], []
    for fv, fvt in zip(face_v_idx, face_vt_idx):
        tri = []
        for vi, vti in zip(fv, fvt):
            key = (int(vi), int(vti))
            if key not in key_to_row:
                key_to_row[key] = len(exp_verts)
                exp_verts.append(positions[vi])
                exp_uvs.append(texcoords[vti])
            tri.append(key_to_row[key])
        exp_faces.append(tri)

    exp_verts = np.array(exp_verts, dtype=np.float32)
    exp_uvs   = np.array(exp_uvs,   dtype=np.float32)
    exp_faces = np.array(exp_faces,  dtype=np.int32)

    mesh = trimesh.Trimesh(vertices=exp_verts, faces=exp_faces, process=False)
    log(1,
        f"Loaded — {len(exp_verts):,} vertices · {len(exp_faces):,} faces · "
        f"{len(texcoords):,} UV coords",
        progress=100)
    return mesh, exp_uvs


# ══════════════════════════════════════════════════════════════════
# Step 2 — Blender: decimate + UV-unwrap (Smart UV Project)
# ══════════════════════════════════════════════════════════════════

def decimate_and_unwrap_blender(orig_obj_path, target_faces, tmp_dir):
    """
    Call Blender headlessly to:
      • Decimate the mesh to ~target_faces
      • UV-unwrap with Smart UV Project (angle-based chart decomposition)
      • Pack UV islands
      • Export OBJ with UVs

    Returns path to the resulting OBJ.
    """
    log(2, f"Blender: decimating to ~{target_faces:,} faces + Smart UV Project …")

    if not os.path.exists(BLENDER_BIN):
        raise RuntimeError(
            f"Blender not found at {BLENDER_BIN}.\n"
            "Install Blender from https://www.blender.org/download/ and try again."
        )
    if not os.path.exists(BLENDER_SCRIPT):
        raise RuntimeError(f"blender_unwrap.py not found at {BLENDER_SCRIPT}")

    out_obj = os.path.join(tmp_dir, "decimated_uv.obj")

    cmd = [
        BLENDER_BIN,
        "--background",
        "--python", BLENDER_SCRIPT,
        "--",
        orig_obj_path,
        out_obj,
        str(target_faces),
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )

    # Print Blender's own output lines (prefixed with [blender_unwrap])
    for line in result.stdout.splitlines():
        if "[blender_unwrap]" in line:
            log(2, f"  {line.strip()}")
    if result.returncode != 0:
        # Print stderr for debugging
        for line in result.stderr.splitlines()[-30:]:
            log(2, f"  [stderr] {line}")
        raise RuntimeError(
            f"Blender process exited with code {result.returncode}. "
            "See log above for details."
        )

    if not os.path.exists(out_obj):
        raise RuntimeError(
            f"Blender did not produce output at {out_obj}. "
            "Check Blender logs above."
        )

    log(2, f"Blender done → {os.path.basename(out_obj)}", progress=100)
    return out_obj


def load_blender_result(obj_path):
    """
    Load the Blender-exported OBJ (decimated mesh + UV coords).
    Returns (uv_mesh, new_uvs) ready for baking.
    """
    log(2, f"Parsing Blender output: {os.path.basename(obj_path)} …")

    positions, texcoords = [], []
    face_v_idx, face_vt_idx = [], []

    with open(obj_path, "r") as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            tok = parts[0]
            if tok == "v":
                positions.append([float(x) for x in parts[1:4]])
            elif tok == "vt":
                texcoords.append([float(x) for x in parts[1:3]])
            elif tok == "f":
                vi, vti = [], []
                for token in parts[1:]:
                    idxs = token.split("/")
                    vi.append(int(idxs[0]) - 1)
                    vti.append(int(idxs[1]) - 1 if len(idxs) > 1 and idxs[1] else 0)
                for k in range(1, len(vi) - 1):
                    face_v_idx.append([vi[0],  vi[k],  vi[k + 1]])
                    face_vt_idx.append([vti[0], vti[k], vti[k + 1]])

    if not texcoords:
        raise RuntimeError(f"No UV coords in Blender result OBJ: {obj_path}")

    positions  = np.array(positions,  dtype=np.float32)
    texcoords  = np.array(texcoords,  dtype=np.float32)
    # blender natively exports bottom-left origin coordinate space, no flip required.
    face_v_idx = np.array(face_v_idx,  dtype=np.int32)
    face_vt_idx= np.array(face_vt_idx, dtype=np.int32)

    key_to_row = {}
    exp_verts, exp_uvs, exp_faces = [], [], []
    for fv, fvt in zip(face_v_idx, face_vt_idx):
        tri = []
        for vi, vti in zip(fv, fvt):
            key = (int(vi), int(vti))
            if key not in key_to_row:
                key_to_row[key] = len(exp_verts)
                exp_verts.append(positions[vi])
                exp_uvs.append(texcoords[vti])
            tri.append(key_to_row[key])
        exp_faces.append(tri)

    exp_verts = np.array(exp_verts, dtype=np.float32)
    exp_uvs   = np.array(exp_uvs,   dtype=np.float32)
    exp_faces = np.array(exp_faces,  dtype=np.int32)

    uv_mesh = trimesh.Trimesh(vertices=exp_verts, faces=exp_faces, process=False)
    log(2,
        f"Optimised mesh — {len(exp_verts):,} UV-vertices · {len(exp_faces):,} faces",
        progress=100)
    return uv_mesh, exp_uvs


# ══════════════════════════════════════════════════════════════════
# Step 3 — Texture baking  (original UV space → new UV space)
# ══════════════════════════════════════════════════════════════════

def _sample_barycentric(pts_u, pts_v, uv0, uv1, uv2):
    v0    = uv1 - uv0
    v1    = uv2 - uv0
    denom = v0[0] * v1[1] - v0[1] * v1[0]
    if abs(denom) < 1e-12:
        return None
    du = pts_u - uv0[0]
    dv = pts_v - uv0[1]
    s  = (du * v1[1] - dv * v1[0]) / denom
    t  = (v0[0] * dv - v0[1] * du) / denom
    r  = 1.0 - s - t
    return r, s, t


def _dilate_seams(img, mask, iterations=8):
    result       = img.copy().astype(np.float32)
    current_mask = mask.copy()
    for _ in range(iterations):
        dilated = binary_dilation(current_mask)
        new_px  = dilated & ~current_mask
        if not np.any(new_px):
            break
        for c in range(3):
            blurred = uniform_filter(result[:, :, c], size=3)
            result[:, :, c] = np.where(new_px, blurred, result[:, :, c])
        current_mask = dilated
    return result.astype(np.uint8)


def bake(orig_mesh, orig_uvs, uv_mesh, new_uvs, texture_path,
         tex_size=2048, batch_size=50_000, dilate_iterations=8):
    """
    For every texel in the new UV atlas:
      1. Find the 3-D position on uv_mesh via barycentric interpolation
      2. Find the nearest point on orig_mesh
      3. Look up that point's colour in texture_path via orig_uvs
      4. Write into the baked texture

    orig_uvs must be aligned to orig_mesh.vertices  (both are expanded format).
    """
    log(3, f"Baking texture {tex_size}×{tex_size} …")

    tex_w, tex_h = tex_size, tex_size
    if texture_path and os.path.exists(texture_path):
        orig_tex     = np.array(Image.open(texture_path).convert("RGB"))
        tex_h, tex_w = orig_tex.shape[:2]
    else:
        orig_tex = None

    # Build expanded original mesh (every vertex has unique uv)
    # orig_mesh + orig_uvs are already in expanded format from load_obj_with_uvs()
    exp_orig_mesh = orig_mesh   # vertices[i] ↔ orig_uvs[i]
    exp_uvs       = orig_uvs

    new_verts   = uv_mesh.vertices
    new_faces   = uv_mesh.faces
    new_normals = uv_mesh.vertex_normals

    baked = np.zeros((tex_size, tex_size, 3), dtype=np.uint8)
    mask  = np.zeros((tex_size, tex_size),    dtype=bool)

    log(3, "  Rasterising UV triangles …", progress=10)
    all_p3d, all_px, all_py = [], [], []

    for face in new_faces:
        uv0, uv1, uv2 = new_uvs[face[0]], new_uvs[face[1]], new_uvs[face[2]]
        p0,  p1,  p2  = new_verts[face[0]], new_verts[face[1]], new_verts[face[2]]

        px0 = max(0,          int(np.floor(min(uv0[0], uv1[0], uv2[0]) * tex_size)))
        px1 = min(tex_size-1, int(np.ceil (max(uv0[0], uv1[0], uv2[0]) * tex_size)))
        py0 = max(0,          int(np.floor(min(uv0[1], uv1[1], uv2[1]) * tex_size)))
        py1 = min(tex_size-1, int(np.ceil (max(uv0[1], uv1[1], uv2[1]) * tex_size)))

        if px0 > px1 or py0 > py1:
            continue

        gx = np.arange(px0, px1 + 1, dtype=np.int32)
        gy = np.arange(py0, py1 + 1, dtype=np.int32)
        gx, gy = np.meshgrid(gx, gy)
        gx = gx.ravel()
        gy = gy.ravel()
        u  = (gx + 0.5) / tex_size
        v  = (gy + 0.5) / tex_size

        result = _sample_barycentric(u, v, uv0, uv1, uv2)
        if result is None:
            continue
        r, s, t = result
        inside = (r >= -1e-5) & (s >= -1e-5) & (t >= -1e-5)
        if not np.any(inside):
            continue

        r, s, t = r[inside], s[inside], t[inside]
        p3d = r[:, None] * p0 + s[:, None] * p1 + t[:, None] * p2
        all_p3d.append(p3d)
        all_px.append(gx[inside])
        all_py.append(gy[inside])

    if not all_p3d:
        log(3, "WARNING: no pixels rasterised — returning blank texture")
        return Image.fromarray(baked)

    all_p3d = np.vstack(all_p3d)
    all_px  = np.concatenate(all_px)
    all_py  = np.concatenate(all_py)
    n_pts   = len(all_p3d)
    log(3, f"  {n_pts:,} pixel samples collected", progress=30)

    # Build geometric cKDTree for lightning-fast proximity query
    log(3, "  Building proximity query on original mesh …", progress=35)
    prox_query = trimesh.proximity.ProximityQuery(exp_orig_mesh)
    colors_out = np.zeros((n_pts, 3), dtype=np.uint8)

    for start in range(0, n_pts, batch_size):
        end     = min(start + batch_size, n_pts)
        chunk   = all_p3d[start:end]
        pct     = int(35 + 55 * end / n_pts)

        closest_pts, _dist, triangle_ids = prox_query.on_surface(chunk)
        valid = triangle_ids >= 0

        if np.any(valid):
            face_ids   = triangle_ids[valid]
            hit_points = closest_pts[valid]

            orig_tri = exp_orig_mesh.vertices[exp_orig_mesh.faces[face_ids]]
            bary     = trimesh.triangles.points_to_barycentric(orig_tri, hit_points)
            bary     = np.clip(bary, 0, 1)
            bary    /= bary.sum(axis=1, keepdims=True).clip(1e-12, None)

            if orig_uvs is not None and orig_tex is not None:
                o_uvs = exp_uvs[exp_orig_mesh.faces[face_ids]]
                iuv   = (bary[:, :, None] * o_uvs).sum(axis=1)

                fx = np.clip(iuv[:, 0] * tex_w - 0.5, 0.0, tex_w - 1.0)
                # Map standard Bottom-Left UV back to Top-to-Bottom image array space:
                fy = np.clip((1.0 - iuv[:, 1]) * tex_h - 0.5, 0.0, tex_h - 1.0)
                x0 = np.floor(fx).astype(np.int32)
                y0 = np.floor(fy).astype(np.int32)
                x1 = np.clip(x0 + 1, 0, tex_w - 1)
                y1 = np.clip(y0 + 1, 0, tex_h - 1)
                wx = (fx - x0)[:, None]
                wy = (fy - y0)[:, None]
                sampled = (
                    (1.0 - wy) * ((1.0 - wx) * orig_tex[y0, x0].astype(np.float32)
                                   +      wx  * orig_tex[y0, x1].astype(np.float32))
                    +      wy  * ((1.0 - wx) * orig_tex[y1, x0].astype(np.float32)
                                   +      wx  * orig_tex[y1, x1].astype(np.float32))
                ).astype(np.uint8)
            else:
                if hasattr(exp_orig_mesh.visual, 'vertex_colors') and len(exp_orig_mesh.visual.vertex_colors) > 0:
                    try:
                        face_colors = exp_orig_mesh.visual.vertex_colors[exp_orig_mesh.faces[face_ids]][:, :, :3]
                        sampled = (bary[:, :, None] * face_colors).sum(axis=1).astype(np.uint8)
                    except Exception:
                        sampled = np.full((len(face_ids), 3), 200, dtype=np.uint8)
                else:
                    sampled = np.full((len(face_ids), 3), 200, dtype=np.uint8)

            colors_chunk = colors_out[start:end]
            colors_chunk[valid] = sampled
            colors_out[start:end] = colors_chunk

        log(3, f"  Baking … {end:,}/{n_pts:,}", progress=pct)

    # Write pixels — flip Y so UV (0,0) = bottom-left maps to image top-left
    out_y = tex_size - 1 - all_py
    baked[out_y, all_px] = colors_out
    mask[out_y,  all_px] = True

    if dilate_iterations > 0:
        log(3, f"  Filling UV seams (iters={dilate_iterations}) …", progress=92)
        baked = _dilate_seams(baked, mask, iterations=dilate_iterations)

    log(3, "Texture bake complete", progress=100)
    return Image.fromarray(baked)


# ══════════════════════════════════════════════════════════════════
# Step 4 — Export optimised GLB
# ══════════════════════════════════════════════════════════════════

def export_glb(uv_mesh, new_uvs, texture_img, path):
    log(4, f"Exporting optimised GLB → {os.path.basename(path)} …")
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=texture_img,
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
        metallicFactor=0.0,
        roughnessFactor=1.0,
    )
    # glTF requires Top-Left UVs. Flip V coordinate from Bottom-Left OBJ space.
    out_uvs = new_uvs.copy()
    out_uvs[:, 1] = 1.0 - out_uvs[:, 1]
    uv_mesh.visual = trimesh.visual.TextureVisuals(uv=out_uvs, material=material)
    uv_mesh.export(path)
    log(4, f"GLB saved — {os.path.getsize(path) // 1024} KB", progress=100)


def export_original_preview(orig_mesh, orig_uvs, texture_path, path):
    log(4, "Exporting original preview GLB …")
    try:
        preview = trimesh.Trimesh(
            vertices=orig_mesh.vertices.copy(),
            faces=orig_mesh.faces.copy(),
            process=False,
        )
        
        if texture_path and os.path.exists(texture_path) and orig_uvs is not None:
            tex = Image.open(texture_path).convert("RGB")
            mat = trimesh.visual.material.PBRMaterial(
                baseColorTexture=tex,
                baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
                metallicFactor=0.0,
                roughnessFactor=1.0,
            )
            # glTF requires Top-Left UVs. Flip V coordinate from Bottom-Left OBJ space.
            out_uvs = orig_uvs.copy()
            out_uvs[:, 1] = 1.0 - out_uvs[:, 1]
            preview.visual = trimesh.visual.TextureVisuals(uv=out_uvs, material=mat)
        else:
            preview.visual = orig_mesh.visual

        preview.export(path)
        log(4, f"Original preview saved — {os.path.getsize(path) // 1024} KB")
    except Exception as e:
        log(4, f"Original preview skipped: {e}")


# ══════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="3D Mesh Optimization Pipeline (Blender UV edition)"
    )
    parser.add_argument("--faces",        type=int, default=2500,
                        help="Target face count for optimised mesh (default 2500)")
    parser.add_argument("--tex-size",     type=int, default=2048,
                        help="Baked texture resolution in pixels (default 2048)")
    parser.add_argument("--dilate-iters", type=int, default=8,
                        help="UV-seam dilation iterations (default 8; 0 disables)")
    parser.add_argument("--obj",     default=ORIGINAL_OBJ,
                        help=f"Input OBJ path (default: assets/original.obj)")
    parser.add_argument("--texture", default=None,
                        help=f"Input texture PNG (optional, falls back to assets/original.png or vertex colors)")
    parser.add_argument("--out",     default=OUTPUT_DIR,
                        help=f"Output directory (default: output/)")

    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    # ── Validate ─────────────────────────────────────────────────────────────
    if not os.path.exists(args.obj):
        raise FileNotFoundError(
            f"OBJ not found: {args.obj}\n"
            f"Place your mesh at: {ORIGINAL_OBJ}"
        )
    if args.texture is None and os.path.exists(ORIGINAL_TEXTURE):
        args.texture = ORIGINAL_TEXTURE

    if args.texture and not os.path.exists(args.texture):
        log(1, f"Warning: Texture {args.texture} not found. Will attempt Vertex Color baking.")
        args.texture = None

    # ── Step 1: Load original OBJ with UV coords ──────────────────────────────
    try:
        orig_mesh, orig_uvs = load_obj_with_uvs(args.obj)
    except RuntimeError:
        log(1, f"No UVs in {args.obj}. Loading as generic Vertex-Color mesh.")
        orig_mesh = trimesh.load(args.obj, process=False, force='mesh')
        orig_uvs  = None

    # ── Step 2: Decimate + UV-unwrap via Blender ──────────────────────────────
    with tempfile.TemporaryDirectory(prefix="mesh_opt_") as tmp_dir:
        blender_obj = decimate_and_unwrap_blender(args.obj, args.faces, tmp_dir)
        uv_mesh, new_uvs = load_blender_result(blender_obj)

        # ── Step 3: Bake ──────────────────────────────────────────────────────
        baked_img = bake(
            orig_mesh, orig_uvs,
            uv_mesh, new_uvs,
            args.texture,
            tex_size=args.tex_size,
            dilate_iterations=args.dilate_iters,
        )

    # ── Save baked texture ─────────────────────────────────────────────────────
    tex_out = os.path.join(args.out, "baked_texture.png")
    baked_img.save(tex_out)
    log(3, f"Texture saved → {os.path.basename(tex_out)}")

    # ── Step 4: Export GLB ────────────────────────────────────────────────────
    glb_path = os.path.join(args.out, "optimized.glb")
    export_glb(uv_mesh, new_uvs, baked_img, glb_path)

    orig_glb = os.path.join(args.out, "original_preview.glb")
    export_original_preview(orig_mesh, orig_uvs, args.texture, orig_glb)

    # ── Stats ──────────────────────────────────────────────────────────────────
    stats = {
        "original":  {"vertices": len(orig_mesh.vertices), "faces": len(orig_mesh.faces)},
        "optimized": {"vertices": len(uv_mesh.vertices),   "faces": len(uv_mesh.faces)},
        "reduction": round(100 * (1 - len(uv_mesh.faces) / len(orig_mesh.faces)), 1),
        "texture":   f"{args.tex_size}×{args.tex_size}",
        "time_sec":  round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    log(4, json.dumps({"COMPLETE": True, "stats": stats}), progress=100)
    print("\n✓ Done. Output files:")
    print(f"  {glb_path}")
    print(f"  {tex_out}")
    print(f"  {orig_glb}")


if __name__ == "__main__":
    main()
