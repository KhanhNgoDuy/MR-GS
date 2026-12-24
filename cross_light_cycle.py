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
    
if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Cross-rendering script parameters")

    # --- Add custom arguments for cross-rendering ---
    parser.add_argument("--model_path_A", type=str, required=True, help="Path to trained model A")
    parser.add_argument("--source_path_A", type=str, required=True, help="Path to source data (images, cameras) for model A")
    parser.add_argument("--model_path_B", type=str, required=True, help="Path to trained model B")
    parser.add_argument("--source_path_B", type=str, required=True, help="Path to source data (images, cameras) for model B")
    parser.add_argument("--image_name_A", type=str, required=True, help="Image name from scene A to get lighting and camera (e.g., 'frame_0001')")
    parser.add_argument("--image_name_B", type=str, required=True, help="Image name from scene A to get lighting and camera (e.g., 'frame_0001')")

    # --- Add original arguments for model/pipeline structure ---
    # We instantiate ModelParams to register its args (e.g., --sh_degree, --mlp_W)
    # The --model_path and --source_path args added by ModelParams will be ignored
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
    
    output_dir = "cross_render_outputs"
    makedirs(output_dir, exist_ok=True)
    name_A = args.source_path_A.split("/")[-2].split("_")[0]
    name_B = args.source_path_B.split("/")[-2].split("_")[0]

    with torch.no_grad():
        
        # 1. & 2. Load gaussian_B + MLP_B and gaussian_A + MLP_A
        gaussians_A, scene_A, background_A = load_scene_components(model, args, args.model_path_A, args.source_path_A, iteration)
        gaussians_B, scene_B, background_B = load_scene_components(model, args, args.model_path_B, args.source_path_B, iteration)

        # --- Find the specified image and camera from Scene A ---
        all_views_A = scene_A.getTrainCameras() + scene_A.getTestCameras()
        view_A_specific = None
        for view in all_views_A:
            if view.image_name == args.image_name_A:
                view_A_specific = view
                break

        # --- Find the specified image and camera from Scene B ---
        all_views_B = scene_B.getTrainCameras() + scene_B.getTestCameras()
        view_B_specific = None
        for view in all_views_B:
            if view.image_name == args.image_name_B:
                view_B_specific = view
                break
        
        if view_A_specific is None:
            print(f"Error: Image name '{args.image_name_A}' not found in scene A cameras.")
            exit()

        print(f"Found view for image: {args.image_name_A}")

        # Get the tensor of the image from scene A
        content_tf = get_transform(train=False)
        img_A_tensor = content_tf(view_A_specific.original_image) 

        save_path_A = os.path.join(output_dir, f"{name_A}_{args.image_name_A}.png")
        torchvision.utils.save_image(img_A_tensor, save_path_A)


        #######################################################################
        # --- Task 1: Reconstruct gaussian_A with light_A ---
        #######################################################################
        
        # 4. Use MLP_A to extract lighting of a view, and save it as light_A.
        light_A_dir, light_A_color, light_A_intensity, light_A_ambient = gaussians_A.compute_sun_params(img_A_tensor, view_A_specific)

        quaternions_A = gaussians_A.get_rotation
        scales_A = gaussians_A.get_scaling
        normal_vectors_A, _ = compute_normal_world_space(quaternions_A, scales_A, view_A_specific.world_view_transform, gaussians_A.get_xyz)
        
        rgb_precomp_A = gaussians_A.compute_gaussian_rgb(light_A_dir, light_A_color, light_A_intensity, light_A_ambient, normal_vectors_A, view_A_specific)
        
        render_pkg_A = render(view_A_specific, gaussians_A, pipeline_params, background_A, override_color=rgb_precomp_A)
        rendering_A = torch.clamp(render_pkg_A["render"], 0.0, 1.0)
        
        save_path_A_relit = os.path.join(output_dir, f"{name_A}_relit.png")
        torchvision.utils.save_image(rendering_A, save_path_A_relit)


        #######################################################################
        # --- Task 2: Relight gaussian_B with light_A ---
        #######################################################################

        light_from_A_dir, light_from_A_color, light_from_A_intensity, light_from_A_ambient = gaussians_B.compute_sun_params(img_A_tensor, view_B_specific)  # camera-relative lights placed relative to the rendering camera
        
        # We render using the *camera from scene A* for a direct comparison
        quaternions_B = gaussians_B.get_rotation
        scales_B = gaussians_B.get_scaling
        normal_vectors_B, _ = compute_normal_world_space(quaternions_B, scales_B, view_B_specific.world_view_transform, gaussians_B.get_xyz)
        
        rgb_precomp_B = gaussians_B.compute_gaussian_rgb(light_from_A_dir, light_from_A_color, light_from_A_intensity, light_from_A_ambient, normal_vectors_B, view_B_specific)

        render_pkg_B = render(view_B_specific, gaussians_B, pipeline_params, background_B, override_color=rgb_precomp_B)
        rendering_B = torch.clamp(render_pkg_B["render"], 0.0, 1.0)
        
        save_path_B_relit = os.path.join(output_dir, f"{name_B}_relit.png")
        torchvision.utils.save_image(rendering_B, save_path_B_relit)


        #######################################################################
        # --- Task 3: Back-project light_A to gaussian_A ---
        #######################################################################
        img_AB_tensor = content_tf(rendering_B) 
        save_path_B_relit_cropped = os.path.join(output_dir, f"{name_B}_relit_cropped.png")
        torchvision.utils.save_image(img_AB_tensor, save_path_B_relit_cropped)
        
        light_AB_dir, light_AB_color, light_AB_intensity, light_AB_ambient = gaussians_A.compute_sun_params(img_AB_tensor, view_A_specific)

        quaternions_A = gaussians_A.get_rotation
        scales_A = gaussians_A.get_scaling
        normal_vectors_A, _ = compute_normal_world_space(quaternions_A, scales_A, view_A_specific.world_view_transform, gaussians_A.get_xyz)
        
        rgb_precomp_A = gaussians_A.compute_gaussian_rgb(light_AB_dir, light_AB_color, light_AB_intensity, light_AB_ambient, normal_vectors_A, view_A_specific)
        
        render_pkg_AB = render(view_A_specific, gaussians_A, pipeline_params, background_A, override_color=rgb_precomp_A)
        rendering_AB = torch.clamp(render_pkg_AB["render"], 0.0, 1.0)
        
        save_path_AB = os.path.join(output_dir, f"{name_A}_cycled.png")
        torchvision.utils.save_image(rendering_AB, save_path_AB)
        print(f"Saved: {save_path_AB}")