#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
# MR-GS evaluation on held-out test views

import os
import numpy as np
import torch
import sys
from tqdm import tqdm
from argparse import ArgumentParser
import json
from pathlib import Path
from torchvision.utils import save_image
from torchvision.transforms.functional import to_pil_image
import importlib
from skimage.metrics import structural_similarity as ssim_skimage
import cv2

# from utils.loss_utils import l1_loss, ssim
from utils.loss_utils import mse2psnr, img2mae, img2mse, img2mse_image
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.normal_utils import compute_normal_world_space
from gaussian_renderer import render
from arguments import ModelParams, PipelineParams, get_combined_args
from scene import Scene, GaussianModel

from train import get_transform


@torch.no_grad()
def eval_report(iteration, scene : Scene, renderArgs, output_path, appearance_lut=None, test_config=None):
    # read test config
    sys.path.append(test_config)
    config = importlib.import_module("test_config").config
    test_tf = get_transform(train=False)

    # Report test and samples of training set
    torch.cuda.empty_cache()
    test_cameras = [c for c in scene.getTestCameras() if c.image_name in config.keys()]

    ssims_unshadowed_scikit, psnrs_unshadowed, mse_unshadowed, mae_unshadowed = [], [], [], []

    image_cache = {}
    image_cache_best, image_cache_masked = {}, {}
        
    for viewpoint in test_cameras:
        image_config = config[viewpoint.image_name]

        gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)

        #get eval mask
        mask_path = image_config["mask_path"]
        if not os.path.exists(mask_path):  # absolute path from another machine: look in <test_config>/eval_mask
            mask_path = os.path.join(test_config, "eval_mask", os.path.basename(mask_path))
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        assert mask is not None, f"evaluation mask not found: {mask_path}"
        mask = cv2.resize(mask, (gt_image.shape[2], gt_image.shape[1]))
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = torch.from_numpy(mask//255).to(device="cuda")
        
        quaternions = scene.gaussians.get_rotation
        scales = scene.gaussians.get_scaling
        normal_vectors, multiplier = compute_normal_world_space(
            quaternions, scales, viewpoint.world_view_transform, scene.gaussians.get_xyz)

        # emb_idx = appearance_lut[viewpoint.image_name]
        light_dir, light_color, light_intensity, light_ambient = scene.gaussians.compute_sun_params(test_tf(viewpoint.original_image), viewpoint)

        # rgb_precomp = scene.gaussians.compute_gaussian_rgb(light_dir, light_color, light_intensity, normal_vectors, viewpoint_cam)
        rgb_precomp = scene.gaussians.compute_gaussian_rgb(light_dir, light_color, light_intensity, light_ambient, normal_vectors, viewpoint)
        render_pkg_unshadowed = render(viewpoint, scene.gaussians, *renderArgs, override_color=rgb_precomp)
        image_unshadowed = torch.clamp(render_pkg_unshadowed["render"], 0.0, 1.0)

        # image_cache[viewpoint.image_name] = (gt_image.detach(), image_unshadowed.detach(), (image_unshadowed*mask).detach())
        image_cache[viewpoint.image_name] = (gt_image.detach(), (image_unshadowed*mask).detach())
        image_cache_best[viewpoint.image_name] = (gt_image.detach(), image_unshadowed.detach())
        image_cache_masked[viewpoint.image_name] = (gt_image.detach(), (image_unshadowed*mask).detach())

        # Compute metrics
        current_psnr = mse2psnr(img2mse(image_unshadowed, gt_image, mask=mask))
        current_mse = img2mse(image_unshadowed, gt_image, mask=mask)
        current_mae = img2mae(image_unshadowed, gt_image, mask=mask)

        psnrs_unshadowed.append((current_psnr, viewpoint.image_name))
        mae_unshadowed.append((current_mae, viewpoint.image_name))
        mse_unshadowed.append((current_mse, viewpoint.image_name))

        unshadowed_np = image_unshadowed.cpu().detach().numpy().transpose(1, 2, 0)
        gt_image_np = gt_image.cpu().detach().numpy().transpose(1, 2, 0)
        
        _, full = ssim_skimage(unshadowed_np, gt_image_np, win_size=5, channel_axis=2, full=True, data_range=1.0)
        mssim_over_mask = (torch.tensor(full).to(device="cuda")*mask.unsqueeze(-1)).sum() / (3*mask.sum())
        ssims_unshadowed_scikit.append((mssim_over_mask, viewpoint.image_name))
        
        print(f"---> {viewpoint.image_name} PSNR: {torch.round(current_psnr, decimals=4)} \t MSE: {torch.round(current_mse, decimals=4)} \t MAE: {torch.round(current_mae, decimals=4)} SSIM: {torch.round(mssim_over_mask, decimals=4)}")

    best_psnr_val, best_psnr_image = max(psnrs_unshadowed, key=lambda x: x[0])
    worst_psnr_val, worst_psnr_image = min(psnrs_unshadowed, key=lambda x: x[0])

    best_mse_val, best_mse_image = min(mse_unshadowed, key=lambda x: x[0])
    worst_mse_val, worst_mse_image = max(mse_unshadowed, key=lambda x: x[0])

    best_mae_val, best_mae_image = min(mae_unshadowed, key=lambda x: x[0])
    worst_mae_val, worst_mae_image = max(mae_unshadowed, key=lambda x: x[0])

    best_ssim_val, best_ssim_image = max(ssims_unshadowed_scikit, key=lambda x: x[0])
    worst_ssim_val, worst_ssim_image = min(ssims_unshadowed_scikit, key=lambda x: x[0])
    
    avg_psnr = np.mean([x[0].cpu() for x in psnrs_unshadowed])
    avg_mse = np.mean([x[0].cpu() for x in mse_unshadowed])
    avg_mae = np.mean([x[0].cpu() for x in mae_unshadowed])
    avg_ssim = np.mean([x[0].cpu() for x in ssims_unshadowed_scikit])

    print("  PSNR unshadowed: {:>12.7f}".format(avg_psnr, ".5"))
    print("  MSE unshadowed: {:>12.7f}".format(avg_mse, ".5"))
    print("  MAE unshadowed: {:>12.7f}".format(avg_mae, ".5"))
    print("  SSIM skimage unshadowed: {:>12.7f}".format(avg_ssim, ".5"))

    torch.cuda.empty_cache()

    out_dict = {
        "iteration": iteration,
        "avg_psnr": avg_psnr.item(),
        "best_psnr": best_psnr_val.item(),
        "worst_psnr": worst_psnr_val.item(),

        "avg_mse": avg_mse.item(),
        "best_mse": best_mse_val.item(),
        "worst_mse": worst_mse_val.item(),

        "avg_mae": avg_mae.item(),
        "best_mae": best_mae_val.item(),
        "worst_mae": worst_mae_val.item(),

        "avg_ssim": avg_ssim.item(),
        "best_ssim": best_ssim_val.item(),
        "worst_ssim": worst_ssim_val.item(),
    }

    output_path = Path(output_path) / "evaluation"
    output_path.mkdir(parents=True, exist_ok=True)

    with open(output_path / 'quantitative.json', 'w') as fp:
        json.dump(out_dict, fp)

    for img in image_cache.keys():
        save_comparison_image(image_cache[img], output_path / f"{img}")

    return out_dict

def save_comparison_image(imgs, filename):
    concatenated = torch.cat([*imgs], dim=2).cpu().clamp(0, 1)
    save_image(concatenated, filename)


# def render_set(iteration, scene, pipeline, background, output_path, appearance_lut, test_config):
#     for _ in range(5):
#         out_dict = eval_report(
#             iteration, scene, renderArgs=(pipeline, background), output_path=output_path, appearance_lut=appearance_lut, test_config=test_config
#         )
def render_set(iteration, scene, pipeline, background, output_path, appearance_lut, test_config):
    results = []
    ### Average the results for N runtimes, as the transformation may contain randomized variables
    for _ in range(1):
        out_dict = eval_report(
            iteration, scene, renderArgs=(pipeline, background),
            output_path=output_path, appearance_lut=appearance_lut, test_config=test_config
        )
        results.append(out_dict)

    # Compute average over 5 runs
    avg_out_dict = {
        "iteration": iteration,
        "avg_psnr": np.mean([r["avg_psnr"] for r in results]),
        "best_psnr": np.mean([r["best_psnr"] for r in results]),
        "worst_psnr": np.mean([r["worst_psnr"] for r in results]),

        "avg_mse": np.mean([r["avg_mse"] for r in results]),
        "best_mse": np.mean([r["best_mse"] for r in results]),
        "worst_mse": np.mean([r["worst_mse"] for r in results]),

        "avg_mae": np.mean([r["avg_mae"] for r in results]),
        "best_mae": np.mean([r["best_mae"] for r in results]),
        "worst_mae": np.mean([r["worst_mae"] for r in results]),

        "avg_ssim": np.mean([r["avg_ssim"] for r in results]),
        "best_ssim": np.mean([r["best_ssim"] for r in results]),
        "worst_ssim": np.mean([r["worst_ssim"] for r in results]),
    }

    # Save averaged results
    output_path = Path(output_path) / "evaluation"
    output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / 'quantitative.json', 'w') as fp:
        json.dump(avg_out_dict, fp)

    # print("\n=== Final averaged results over 5 runs ===")
    for k, v in avg_out_dict.items():
        print(f"{k}: {v:.6f}")

    return avg_out_dict

    
    
def render_sets(dataset : ModelParams, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool, test_config: str):
    dataset.load_normal = bool(getattr(dataset, 'encoder_sky_mask', False))   # sky masks (loaded with normals) are needed by the LEM input
    with torch.no_grad():

        # gaussians = GaussianModel(dataset.sh_degree, dataset.with_mlp, dataset.mlp_W, dataset.mlp_D, dataset.N_a, dataset.N_light)
        gaussians = GaussianModel(
            dataset.sh_degree,dataset.with_mlp, dataset.mlp_W, dataset.mlp_D, dataset.N_a, 
            dataset.N_light, encoder_args=dataset.encoder_args, projection_dim=dataset.projection_dim,
        ambient_sh_degree=getattr(dataset, 'ambient_sh_degree', 0),
        light_frame=getattr(dataset, 'light_frame', 'camera'), encoder_pool=getattr(dataset, 'encoder_pool', 'avg'),
        encoder_sky_mask=getattr(dataset, 'encoder_sky_mask', False), ambient_mode=getattr(dataset, 'ambient_mode', 'relu'),
        vgg_layer=getattr(dataset, 'vgg_layer', 'relu5_1'), spatial_thumb=not getattr(dataset, 'spatial_no_thumb', False), spatial_grid=getattr(dataset, 'spatial_grid', 4)
        )
        scene = Scene(dataset, gaussians, load_iteration=iteration)

        if gaussians.with_mlp:
            gaussians.mlp.eval()
            # gaussians.embedding.eval()

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        with open(os.path.join(dataset.model_path, "appearance_lut.json")) as handle:
            appearance_lut = json.loads(handle.read())

        render_set(iteration, scene, pipeline, background, dataset.model_path, appearance_lut, test_config)
        

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--test_config", default="", type=str)
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)
    render_sets(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test, args.test_config)