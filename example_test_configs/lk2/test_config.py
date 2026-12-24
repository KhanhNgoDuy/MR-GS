import os

# Test photos of this scene and their evaluation masks.
# Mask paths are relative to this file: put the masks in eval_mask/ next to it.
_DIR = os.path.dirname(os.path.abspath(__file__))

config = {
    "01-08_07_30_IMG_6710.JPG": {"mask_path": os.path.join(_DIR, "eval_mask", "01-08_07_30_IMG_6710.png")},
    "08-08_16_00_IMG_7850.JPG": {"mask_path": os.path.join(_DIR, "eval_mask", "08-08_16_00_IMG_7850.png")},
    "28-07_10_00_DSC_0055.jpg": {"mask_path": os.path.join(_DIR, "eval_mask", "28-07_10_00_DSC_0055.png")},
    "29-07_12_00_IMG_5424.JPG": {"mask_path": os.path.join(_DIR, "eval_mask", "29-07_12_00_IMG_5424.png")},
    "29-07_20_30_IMG_5607.JPG": {"mask_path": os.path.join(_DIR, "eval_mask", "29-07_20_30_IMG_5607.png")},
}
