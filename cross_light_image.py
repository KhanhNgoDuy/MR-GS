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
import torch
from scene import Scene
import os
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
from utils.normal_utils import compute_normal_world_space
from train import get_transform
from PIL import Image
import torchvision.transforms as transforms
import re


def load_scene_components(model_params_args, cli_args, model_path, source_path, iteration):
    """
    Loads the Gaussian model, Scene, and background tensor for a specific model path.
    """
    print(f"Loading scene from: {model_path}")
    
    # Create a ModelParams object from the *shared* CLI args (SH degree, MLP dims, etc.)
    dataset = model_params_args.extract(cli_args)
    
    # *Override* the paths with the specific ones for this scene
    dataset.model_path = model_path
    dataset.source_path = source_path
    dataset.load_normal = eval(dataset.load_normal) # From original code

    gaussians = GaussianModel(
        dataset.sh_degree, dataset.with_mlp, dataset.mlp_W, dataset.mlp_D, dataset.N_a,
        dataset.N_light, encoder_args=dataset.encoder_args, projection_dim=dataset.projection_dim,
        ambient_sh_degree=getattr(dataset, 'ambient_sh_degree', 0),
        light_frame=getattr(dataset, 'light_frame', 'camera'), encoder_pool=getattr(dataset, 'encoder_pool', 'avg'),
        encoder_sky_mask=getattr(dataset, 'encoder_sky_mask', False), ambient_mode=getattr(dataset, 'ambient_mode', 'relu'),
        vgg_layer=getattr(dataset, 'vgg_layer', 'relu5_1'), spatial_thumb=not getattr(dataset, 'spatial_no_thumb', False), spatial_grid=getattr(dataset, 'spatial_grid', 4)
    )
    
    scene = Scene(dataset, gaussians, load_iteration=iteration)
    
    if gaussians.with_mlp:
        gaussians.mlp.eval()
        
    background_tensor = torch.tensor([1,1,1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
    
    return gaussians, scene, background_tensor
    
# ... (existing imports and load_scene_components function remain the same)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Cross-rendering script parameters")

    # --- Add custom arguments for cross-rendering ---
    parser.add_argument("--source_path_A", type=str, required=True, help="Path to source data (images, cameras) for model A")
    parser.add_argument("--camera_A", type=str, required=True, help="Image name from scene A to get lighting and camera (e.g., 'frame_0001')")
    
    # Target lighting is pulled from every image in folder_B
    parser.add_argument("--folder_B", type=str, required=True, help="Path to the folder containing images for scene B (for relighting)")

    # --- Add original arguments for model/pipeline structure ---
    model = ModelParams(parser)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--quiet", action="store_true")

    args = get_combined_args(parser)
    
    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Extract shared pipeline parameters
    pipeline_params = pipeline.extract(args)
    iteration = args.iteration
    
    output_dir = "outputs_inference"
    output_dir = os.path.join(args.model_path, output_dir)
    makedirs(output_dir, exist_ok=True)
    name_A = args.source_path_A.split("/")[-2].split("_")[0]
    
    # List all image files in the specified folder
    image_files_B = sorted([
        f for f in os.listdir(args.folder_B) 
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ])
    
    if not image_files_B:
        print(f"Error: No images found in folder '{args.folder_B}'.")
        exit()

    with torch.no_grad():
        
        # 1. & 2. Load gaussian_A + MLP_A
        gaussians_A, scene_A, background_A = load_scene_components(model, args, args.model_path, args.source_path_A, iteration)

        # --- Find the specified camera from Scene A (only done once) ---
        all_views_A = scene_A.getTrainCameras() + scene_A.getTestCameras()
        view_A_specific = None
        for view in all_views_A:
            if view.image_name == args.camera_A:
                view_A_specific = view
                break
        
        if view_A_specific is None:
            print(f"Error: Image name '{args.camera_A}' not found in scene A cameras.")
            exit()

        print(f"Found view for camera: {args.camera_A}")

        # Pre-calculate normals since the geometry (gaussians_A) and camera (view_A_specific) are constant
        quaternions_A = gaussians_A.get_rotation
        scales_A = gaussians_A.get_scaling
        normal_vectors_A, _ = compute_normal_world_space(quaternions_A, scales_A, view_A_specific.world_view_transform, gaussians_A.get_xyz)
        
        # Reconstruct view for sanity check (only done once)
        content_tf = get_transform(train=False)
        cam_view = content_tf(view_A_specific.original_image).cuda()
        save_path_cam = os.path.join(output_dir, f"cam_ref_{args.camera_A}.png")
        torchvision.utils.save_image(cam_view, save_path_cam)
        
        light_A_dir, light_A_color, light_A_intensity, light_A_ambient = gaussians_A.compute_sun_params(cam_view, view_A_specific)
        rgb_precomp_A = gaussians_A.compute_gaussian_rgb(light_A_dir, light_A_color, light_A_intensity, light_A_ambient, normal_vectors_A, view_A_specific)
        
        render_pkg_A = render(view_A_specific, gaussians_A, pipeline_params, background_A, override_color=rgb_precomp_A)
        rendering_A = torch.clamp(render_pkg_A["render"], 0.0, 1.0)
        
        save_path_A_recon = os.path.join(output_dir, f"{name_A}_recon_{args.camera_A}.png")
        torchvision.utils.save_image(rendering_A, save_path_A_recon)
        
        print(f"Starting inference for {len(image_files_B)} images from {args.folder_B}...")
        
        # Loop through all images in folder_B
        for image_file_B in image_files_B:
            
            full_path_B = os.path.join(args.folder_B, image_file_B)
            image_name_B_base = os.path.splitext(image_file_B)[0]
            
            print(f"Processing image: {image_file_B}")
            
            # --- Load ref image B (for lighting extraction) ---
            ref_view = Image.open(full_path_B)
            transform = transforms.Compose([
                transforms.PILToTensor()
            ])
            # Reuse content_tf from above
            ref_view = transform(ref_view) / 255.
            ref_view = content_tf(ref_view).cuda()
            
            # Save the reference image
            save_path_ref = os.path.join(output_dir, f"ref_{image_name_B_base}.png")
            torchvision.utils.save_image(ref_view, save_path_ref)

            #######################################################################
            # --- Task: Reconstruct gaussian_A with light from ref_view ---
            #######################################################################
            
            # 4. Use MLP_A to extract lighting of the current ref view, then apply it to gaussian_A.
            # Normal vectors are pre-calculated outside the loop.
            light_B_dir, light_B_color, light_B_intensity, light_B_ambient = gaussians_A.compute_sun_params(ref_view, view_A_specific)  # no pose for an external photo: its camera-relative lights are placed relative to the rendering camera
            rgb_precomp_B = gaussians_A.compute_gaussian_rgb(light_B_dir, light_B_color, light_B_intensity, light_B_ambient, normal_vectors_A, view_A_specific)
            
            render_pkg_B = render(view_A_specific, gaussians_A, pipeline_params, background_A, override_color=rgb_precomp_B)
            rendering_B = torch.clamp(render_pkg_B["render"], 0.0, 1.0)
            
            # Save the relit result, using the current reference image name in the filename
            save_path_A_relit = os.path.join(output_dir, f"{name_A}_relit_{image_name_B_base}.png")
            torchvision.utils.save_image(rendering_B, save_path_A_relit)
            
            print(f"Saved relit image to: {save_path_A_relit}")