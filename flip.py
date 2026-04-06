import numpy as np
from PIL import Image
import os

assets_dir = os.path.join(os.path.dirname(__file__), "assets")
orig = os.path.join(assets_dir, "original.png")
if os.path.exists(orig):
    img = np.array(Image.open(orig).convert("RGB"))
    img = np.flipud(img)
    out_path = os.path.join(assets_dir, "original_flipped.png")
    Image.fromarray(img).save(out_path)
    print(f"Saved flipped texture to {out_path}")
else:
    print("original.png not found")
