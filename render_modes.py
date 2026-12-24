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
import pandas as pd
import torch
from scene import Scene
import os
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
import json
from utils.sh_vis_utils import shReconstructDiffuseMap
from utils.normal_utils import compute_normal_world_space
import imageio.v2 as im
import torch.nn.functional as F

from utils.sh_utils import eval_directional_light_GSPhong
from train import get_transform

def _normalize(image):
    min_vals = image.view(image.shape[0], -1).min(dim=1)[0].view(-1, 1, 1)
    max_vals = image.view(image.shape[0], -1).max(dim=1)[0].view(-1, 1, 1)
    image_normalized = (image - min_vals) / (max_vals - min_vals + 1e-8)
    return image_normalized

def render_set(model_path, imgs_subset, iteration, views, train_cameras, gaussians, pipeline, background, 
               appearance_lut, appearance_list = None, only_from_appearence_list = False):
    
    if only_from_appearence_list:
        assert appearance_list is not None, 'only_from_appearences_list requires appearance_list'

    render_path = os.path.join(model_path, imgs_subset, "ours_{}".format(iteration), "renders")
    makedirs(render_path, exist_ok=True)

    if appearance_list:
        appearance_df = pd.read_csv(appearance_list, delimiter=';', index_col=0)

    diffuse_coef, specular_coef = gaussians.get_diffuse.clone(), gaussians.get_specular.clone()
    gaussian_attrs = {"diffuse_coef": diffuse_coef, "specular_coef": specular_coef}
    
    content_tf = get_transform(train=False)

    for render_idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        if only_from_appearence_list and view.image_name not in appearance_df.index.tolist():
            continue
        
        quaternions = gaussians.get_rotation
        scales = gaussians.get_scaling
        normal_vectors, multiplier = compute_normal_world_space(quaternions, scales, view.world_view_transform, gaussians.get_xyz)

        rgb_precomp = gaussians.get_ambient


        render_pkg = render(view, gaussians, pipeline, background, override_color=rgb_precomp)
        ambient_coef = render_pkg["render"]
        normals = render_pkg["rend_normal"]
        normals = render_pkg["rend_normal"]
        normals_view = render_pkg["view_normal"]
        normals_surf = render_pkg["surf_normal"]
        depth_surf = render_pkg["surf_depth"]
        depth_surf = _normalize(depth_surf)
        normals_view = (normals_view + 1.0) / 2
        combined_rendering = torch.cat((view.original_image, torch.clamp(ambient_coef, 0.0 ,1.0)), 2)
        torchvision.utils.save_image(combined_rendering, os.path.join(render_path, view.image_name + "_ambient_coef.png"))
        torchvision.utils.save_image(normals*0.5+0.5, os.path.join(render_path, view.image_name + "_normals_world.png"))
        torchvision.utils.save_image(normals_view, os.path.join(render_path, view.image_name + "_normals_view.png"))
        torchvision.utils.save_image(normals_surf*0.5+0.5, os.path.join(render_path, view.image_name + "_normals_surf.png"))
        torchvision.utils.save_image(depth_surf, os.path.join(render_path, view.image_name + "_depth_surf.png"))
        
        # diffuse, specular coefficients
        for attr in gaussian_attrs.keys():
            rgb_precomp = gaussian_attrs[attr]
            if attr == "specular_coef":
                rgb_precomp = rgb_precomp.repeat(1, 3)
            render_pkg = render(view, gaussians, pipeline, background, override_color=rgb_precomp)
            rendering = render_pkg["render"]
            combined_rendering = torch.cat((view.original_image, rendering), 2)
            torchvision.utils.save_image(combined_rendering, os.path.join(render_path, view.image_name + f"_{attr}.png"))            

        # Recreate imgs is possible only for train cameras
        # if "train" in imgs_subset:
        if True:
            split = "train" if "train" in imgs_subset else "test"

            # get sh env map
            # appearance_idx = appearance_lut[view.image_name]
            # light_dir, light_color, light_intensity = gaussians.compute_sun_params(view.image_name)
            light_dir, light_color, light_intensity, light_ambient = gaussians.compute_sun_params(content_tf(view.original_image), view)
            
            #unshadowed version
            rgb_precomp = gaussians.compute_gaussian_rgb(light_dir, light_color, light_intensity, light_ambient, normal_vectors, view)
            render_pkg = render(view, gaussians, pipeline, background, override_color=rgb_precomp)
            rendering = torch.clamp(render_pkg["render"], 0.0, 1.0)
            combined_rendering = torch.cat((view.original_image, rendering), 2)
            torchvision.utils.save_image(combined_rendering, os.path.join(render_path, view.image_name + f"_recreate_{split}.png"))

            ### other lighting components
            # diffuse, specular
            ambient_color, diffuse_color, specular_color, light_color_norm, light_intensity = eval_directional_light_GSPhong(
                normal_vectors, view, light_dir, light_color, light_intensity, light_ambient, gaussians, return_separate=True)
            color_types = ["ambient", "diffuse", "specular"]
            for rgb_precomp, name in zip([ambient_color, diffuse_color, specular_color], color_types):
                if name == "specular":
                    rgb_precomp = rgb_precomp.repeat(1, 3)
                render_pkg = render(view, gaussians, pipeline, background, override_color=rgb_precomp)
                rendering = torch.clamp(render_pkg["render"], 0.0, 1.0)
                combined_rendering = torch.cat((view.original_image, rendering), 2)
                torchvision.utils.save_image(combined_rendering, os.path.join(render_path, view.image_name + f"_{name}.png"))
            
            # lightings
            N_light = light_color_norm.shape[0]
            patch_H = 1024 // N_light
            patch_W = 344 // N_light
            grid_cols = 4

            light_types = ["light_color_norm", "light_intensity"]
            for light, name in zip([light_color_norm, light_intensity], light_types):
                if name == "light_color_norm":
                    # light_color_norm: [N_light, 3]
                    imgs = light.view(-1, 3, 1, 1)
                elif name == "light_intensity":
                    # light_intensity: [N_light]
                    gray = light.view(-1, 1, 1, 1)
                    gray = gray.expand(-1, 3, 1, 1)
                    imgs = gray

                # Resize each light patch to [3, patch_res, patch_res]
                imgs = F.interpolate(imgs, size=(patch_W, patch_H), mode='nearest')  # [N_light, 3, patch_res, patch_res]

                # Save as grid (grid_W = nrow controls columns)
                torchvision.utils.save_image(
                    imgs,
                    os.path.join(render_path, view.image_name + f"_{name}.png"),
                    nrow=grid_cols,
                    padding=2
                )

        if appearance_list:
            appearance_img_names = appearance_df.loc[view.image_name].appearance_imgs.split(',')
            for app_name in appearance_img_names:

                #get appearance idx and image
                if app_name in appearance_lut:
                    appearance_idx = appearance_lut[app_name]
                else:
                    print(f"Key '{app_name}' not found in appearance_lut")
                    continue
                appearance_idx = appearance_lut[app_name]
                app_cam = [c for c in train_cameras if c.image_name == app_name][0]
                app_image = app_cam.original_image
                
                n_rows = view.original_image.shape[1]
                n_cols = int(app_image.shape[2]*ambient_coef.shape[1]/app_image.shape[1])
                app_image_viz = torch.nn.functional.interpolate(app_image.unsqueeze(0), (n_rows, n_cols))
                app_image_viz = torch.clamp(app_image_viz, min=0.0, max = 1.0)
                
                #get new sh env, save it
                light_dir, light_color, light_intensity, light_ambient = gaussians.compute_sun_params(content_tf(app_image), app_cam)
                
                # unshadowed version
                rgb_precomp = gaussians.compute_gaussian_rgb(light_dir, light_color, light_intensity, light_ambient, normal_vectors, view)
                render_pkg = render(view, gaussians, pipeline, background, override_color=rgb_precomp)
                rendering = torch.clamp(render_pkg["render"], 0.0, 1.0)
                combined_rendering = torch.cat((view.original_image, app_image_viz.squeeze(), rendering), 2)
                torchvision.utils.save_image(combined_rendering, os.path.join(render_path, '{}_to_{}'.format(view.image_name, app_name) + "_unshadowed.png"))


def render_sets(dataset : ModelParams, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool, appearance_list = None, only_from_appearance_list = False):
    dataset.load_normal = False
    with torch.no_grad():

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

        if not skip_train:
             render_set(dataset.model_path, "render_train", scene.loaded_iter, scene.getTrainCameras(), scene.getTrainCameras(), gaussians,
                        pipeline, background, appearance_lut, appearance_list=appearance_list, only_from_appearence_list=only_from_appearance_list)

        if not skip_test:
            print("Running test")
            render_set(dataset.model_path, "render_test", scene.loaded_iter, scene.getTestCameras(), scene.getTrainCameras(), gaussians,
                        pipeline, background, appearance_lut, appearance_list=appearance_list, only_from_appearence_list=only_from_appearance_list)

       
if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--appearance_list", type=str, default = '')
    parser.add_argument("--only_from_appearance_list", action="store_true")
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)
    render_sets(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test, 
                args.appearance_list, args.only_from_appearance_list)