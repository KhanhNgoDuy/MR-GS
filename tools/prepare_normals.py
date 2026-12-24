"""Monocular normal priors for the normal loss (Marigold, end-to-end fine-tuned normals).

For every photo in <scene>/undistorted/images/ this writes a normal map with the same
file name to <scene>/undistorted/normals/. Existing files are skipped, so the script can
be resumed.

    python tools/prepare_normals.py --source_path /path/to/lk2/undistorted

Requires: pip install diffusers transformers accelerate
"""
import argparse
from pathlib import Path

import diffusers
import torch
from diffusers import DiffusionPipeline
from tqdm import tqdm

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source_path", required=True, help="scene folder containing images/ (the -s path used for training)")
    args = parser.parse_args()

    rgb_dir = Path(args.source_path) / "images"
    out_dir = Path(args.source_path) / "normals"
    out_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in rgb_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)

    pipe = DiffusionPipeline.from_pretrained(
        "GonzaloMG/stable-diffusion-e2e-ft-normals",
        custom_pipeline="GonzaloMG/marigold-e2e-ft-normals",
    ).to("cuda" if torch.cuda.is_available() else "cpu")

    for rgb in tqdm(images, desc="Normals"):
        save_path = out_dir / rgb.name          # same file name as the photo
        if save_path.exists():
            continue
        image = diffusers.utils.load_image(rgb.as_posix())
        normals = pipe(image)
        pipe.image_processor.visualize_normals(normals.prediction)[0].save(save_path)


if __name__ == "__main__":
    main()
