import os

# Test photos of this scene and their evaluation masks.
# Mask paths are relative to this file: put the masks in eval_mask/ next to it.
_DIR = os.path.dirname(os.path.abspath(__file__))

config = {
    "01-09_14_00_IMG_0706.JPG": {"mask_path": os.path.join(_DIR, "eval_mask", "01-09_14_00_IMG_0706.png")},
    "24-08_11_30_IMG_9690.JPG": {"mask_path": os.path.join(_DIR, "eval_mask", "24-08_11_30_IMG_9690.png")},
    "24-08_16_30_IMG_0061.JPG": {"mask_path": os.path.join(_DIR, "eval_mask", "24-08_16_30_IMG_0061.png")},
    "25-08_19_30_IMG_0306.JPG": {"mask_path": os.path.join(_DIR, "eval_mask", "25-08_19_30_IMG_0306.png")},
    "31-08_07_30_IMG_0501.JPG": {"mask_path": os.path.join(_DIR, "eval_mask", "31-08_07_30_IMG_0501.png")},
}
