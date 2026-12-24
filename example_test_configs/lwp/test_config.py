import os

# Test photos of this scene and their evaluation masks.
# Mask paths are relative to this file: put the masks in eval_mask/ next to it.
_DIR = os.path.dirname(os.path.abspath(__file__))

config = {
    "01-09_14_00_IMG_0821.JPG": {"mask_path": os.path.join(_DIR, "eval_mask", "01-09_14_00_IMG_0821.png")},
    "24-08_11_30_IMG_9765.JPG": {"mask_path": os.path.join(_DIR, "eval_mask", "24-08_11_30_IMG_9765.png")},
    "24-08_16_30_IMG_0216.JPG": {"mask_path": os.path.join(_DIR, "eval_mask", "24-08_16_30_IMG_0216.png")},
    "25-08_19_30_IMG_0406.JPG": {"mask_path": os.path.join(_DIR, "eval_mask", "25-08_19_30_IMG_0406.png")},
    "31-08_07_30_IMG_0631.JPG": {"mask_path": os.path.join(_DIR, "eval_mask", "31-08_07_30_IMG_0631.png")},
}
