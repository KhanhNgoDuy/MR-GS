"""Sky masks (SegFormer-B5 trained on ADE20K, class "sky").

For every photo in <scene>/undistorted/images/ this writes a binary mask (255 = sky)
with the same file name to <scene>/undistorted/sky_masks/. The sky mask removes the sky
from the normal loss. Existing files are skipped, so the script can be resumed.

    python tools/prepare_sky_masks.py --source_path /path/to/lk2/undistorted

Requires: pip install transformers
"""
import argparse
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
MODEL_NAME = "nvidia/segformer-b5-finetuned-ade-640-640"
SKY_LABEL_ID = 2  # "sky" in ADE20K


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source_path", required=True, help="scene folder containing images/ (the -s path used for training)")
    args = parser.parse_args()

    rgb_dir = Path(args.source_path) / "images"
    out_dir = Path(args.source_path) / "sky_masks"
    out_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in rgb_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = AutoModelForSemanticSegmentation.from_pretrained(MODEL_NAME).to(device).eval()

    for image_path in tqdm(images, desc="Sky masks"):
        save_path = out_dir / image_path.name   # same file name as the photo
        if save_path.exists():
            continue
        image = Image.open(image_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
        logits = torch.nn.functional.interpolate(logits, size=image.size[::-1], mode="bilinear", align_corners=False)
        sky = logits.argmax(dim=1)[0] == SKY_LABEL_ID
        Image.fromarray((sky * 255).byte().cpu().numpy(), mode="L").save(save_path)


if __name__ == "__main__":
    main()
