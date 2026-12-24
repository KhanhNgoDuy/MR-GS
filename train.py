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
# MR-GS training script

import os
import math
import numpy as np
import torch
from utils.sh_utils import ambient_sh_basis, fibonacci_dirs
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, OptimizationParams
import json
import torchvision
import torch.nn.functional as F
from torchvision.transforms.functional import to_pil_image
from torchvision import transforms
from pathlib import Path
from utils.normal_utils import compute_normal_world_space
from utils.loss_utils import diffuse_rgb_loss, first_order_edge_aware_loss, sky_normal_smoothness_loss, tv_loss
from utils.train_utils import prepare_output_and_logger, training_report, update_lambdas
import random


def get_transform(train):
    if train:
        crop = transforms.RandomCrop(256)
    else:
        crop = transforms.CenterCrop(256)
    transform_list = [
        transforms.Resize(size=(256, 256)),
        # transforms.RandomHorizontalFlip(p=0.5),
        # transforms.RandomRotation(degrees=10),   # small rotations
        # transforms.RandomAffine(
        #     degrees=0,
        #     translate=(0.1, 0.1),   # simulate viewpoint shifts
        #     scale=(0.9, 1.1),
        #     shear=5
        # ),
        # transforms.RandomCrop(256),
        crop
    ]
    return transforms.Compose(transform_list)


def randomly_apply_mask(data_tensor, mask_tensor, probability=0.5):
    if random.random() < probability:
        mask_tensor = mask_tensor.to(data_tensor.device)
        return data_tensor * mask_tensor
    else:
        return data_tensor


def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint):
    # dataset.load_normal = eval(dataset.load_normal)
    dataset.load_normal = True
    assert opt.warmup <= opt.start_shadowed

    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(
        dataset.sh_degree,dataset.with_mlp, dataset.mlp_W, dataset.mlp_D, dataset.N_a, 
        dataset.N_light, encoder_args=dataset.encoder_args, projection_dim=dataset.projection_dim,
        ambient_sh_degree=getattr(dataset, 'ambient_sh_degree', 0),
        light_frame=getattr(dataset, 'light_frame', 'camera'), encoder_pool=getattr(dataset, 'encoder_pool', 'avg'),
        encoder_sky_mask=getattr(dataset, 'encoder_sky_mask', False), ambient_mode=getattr(dataset, 'ambient_mode', 'relu'),
        vgg_layer=getattr(dataset, 'vgg_layer', 'relu5_1'), spatial_thumb=not getattr(dataset, 'spatial_no_thumb', False), spatial_grid=getattr(dataset, 'spatial_grid', 4)
    )
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    
    # --- Data transform for VGG --- #
    content_tf = get_transform(train=True)

    # --- Define a blur transform for the sky loss ---
    # We want a large blur to average out cloud details.
    # Tune these values based on your results.
    sky_blur_transform = transforms.GaussianBlur(kernel_size=31, sigma=15)
    
    # if checkpoint:
    #     (model_params, first_iter) = torch.load(checkpoint)
    #     checkpoint_dir = os.path.dirname(checkpoint)
    #     gaussians.restore(model_params, opt)
    #     if gaussians.with_mlp:
    #         gaussians.mlp.load_state_dict(torch.load(os.path.join(checkpoint_dir, "chkpnt_mlp" + str(first_iter) + ".pth")))
    #         gaussians.embedding.load_state_dict(torch.load(os.path.join(checkpoint_dir, "chkpnt_embedding" + str(first_iter) + ".pth")))
    #     else:
    #         gaussians.env_params.load_state_dict(torch.load(os.path.join(checkpoint_dir, "chkpnt_env" + str(first_iter) + ".pth")))
    #     gaussians.optimizer_env.load_state_dict(torch.load(os.path.join(checkpoint_dir, "chkpnt_optimizer_env" + str(first_iter) + ".pth")))
    bg_color = [1, 1, 1, 1] if dataset.white_background else [0, 0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    #prepare look up table for appearance (lightning)
    viewpoint_stack = scene.getTrainCameras().copy()
    appearance_lut = {}
    for i, s in enumerate(viewpoint_stack):
        appearance_lut[s.image_name] = i
    with open(os.path.join(scene.model_path, "appearance_lut.json"), "w") as outfile: 
        json.dump(appearance_lut, outfile)
    
    viewpoint_stack = None

    print("\nSaving Gaussians before trainig")
    scene.save(0)
    
    debug_cam = None
    debug_cam_list = scene.getTestCameras().copy()
    for cam in debug_cam_list:
        if cam.image_name == "24-08_16_30_IMG_0041.JPG":
            debug_cam = cam
            break
        
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):    
        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        gt_image = viewpoint_cam.original_image
        mask = viewpoint_cam.mask
        sky_mask = viewpoint_cam.sky_masks
        if opt.loss_sky_mask:
            # no supervision on the sky at all: drop sky pixels from every loss that uses `mask`
            mask = mask * (sky_mask[:1].to(mask.device) < 0.5).float()

        # compute env sh for given camera; like NerfOSR - add small random noise for env map
        
        # LEM input augmentation (camera frame): flip / rotate the full-resolution image (before the square resize, so it is a
        # true camera roll), and rotate the predicted lights back with aug_R (see GaussianModel.compute_sun_params)
        aug_R = None
        lem_input = gt_image
        if opt.lem_aug_flip > 0 or opt.lem_aug_rot > 0:
            assert not dataset.encoder_sky_mask and opt.sky_mask_prob == 0 and opt.lambda_sky_consistency == 0, \
                "LEM augmentation is not combined with sky-masked LEM input"
            aug_R = torch.eye(3)
            if random.random() < opt.lem_aug_flip:
                lem_input = lem_input.flip(-1)
                aug_R = torch.diag(torch.tensor([-1., 1., 1.])) @ aug_R
            if opt.lem_aug_rot > 0:
                th = random.uniform(-opt.lem_aug_rot, opt.lem_aug_rot)
                lem_input = torchvision.transforms.functional.rotate(lem_input, th, interpolation=torchvision.transforms.InterpolationMode.BILINEAR)
                c, s_ = math.cos(math.radians(th)), math.sin(math.radians(th))
                aug_R = torch.tensor([[c, s_, 0.], [-s_, c, 0.], [0., 0., 1.]]) @ aug_R
        gt_image_transformed = content_tf(lem_input)
        loss_sky_consistency = 0.
        if opt.sky_mask_prob > 0 or opt.lambda_sky_consistency > 0:
            # LEM on the sky-masked image (sky -> black, as in the synthetic renders); one of the two predictions renders the
            # image (masked with prob. sky_mask_prob), and their light directions are pulled together (colour/ambient stay free)
            m = torch.nn.functional.interpolate(sky_mask[:1].float()[None].to(gt_image_transformed.device), size=gt_image_transformed.shape[-2:], mode="bilinear", align_corners=False)[0]
            masked_input = gt_image_transformed * (m < 0.5).float()
            use_masked = random.random() < opt.sky_mask_prob
            if opt.lambda_sky_consistency > 0:
                pred_full = gaussians.compute_sun_params(gt_image_transformed, viewpoint_cam)
                pred_mask = gaussians.compute_sun_params(masked_input, viewpoint_cam)
                w = (pred_full[2] + pred_mask[2]).detach(); w = w / w.sum()          # intensity weights [N_light]
                loss_sky_consistency = opt.lambda_sky_consistency * (w * (1 - (pred_full[0] * pred_mask[0]).sum(-1))).sum()
                light_dir, light_color, light_intensity, light_ambient = pred_mask if use_masked else pred_full
            else:
                light_dir, light_color, light_intensity, light_ambient = gaussians.compute_sun_params(masked_input if use_masked else gt_image_transformed, viewpoint_cam)
        else:
            light_dir, light_color, light_intensity, light_ambient = gaussians.compute_sun_params(gt_image_transformed, viewpoint_cam, aug_R=aug_R)
        # light_dir, light_color, light_intensity, light_ambient = gaussians.compute_sun_params(randomly_apply_mask(gt_image_transformed, content_tf(sky_mask)))
        # loss_ambient_light = opt.lambda_ambient_light * (light_ambient ** 2).mean()      # l2 reg
        sh_random_noise = torch.randn_like(light_dir) * opt.lambda_ray_jittering
        light_dir = F.normalize(light_dir + sh_random_noise, dim=-1)


        #get normals in world space
        quaternions = gaussians.get_rotation
        scales = gaussians.get_scaling
        normal_vectors, multiplier = compute_normal_world_space(quaternions, scales, viewpoint_cam.world_view_transform, gaussians.get_xyz)
        
        # Update loss lambdas depending on shadowed/unshadowed mode
        lambdas = update_lambdas(iteration, opt)
        unshadowed_image_loss_lambda = lambdas["unshadowed_image_loss_lambda"]
        lambda_normal = lambdas["lambda_normal"]
        lambda_dist = lambdas["lambda_dist"]

        ### Smoothness Prior
        loss_attrs = {
            "ambient": 0,
            "diffuse": 0,
            "specular": 0,
        }
        for attr in loss_attrs.keys():
            lambda_attr = getattr(opt, f"lambda_{attr}_smooth")
            if lambda_attr == 0:
                continue
            rgb_precomp_attr = getattr(gaussians, f"get_{attr}")
            if rgb_precomp_attr.shape[-1] == 1:
                rgb_precomp_attr = rgb_precomp_attr.repeat(1, 3)
            render_pkg_attr = render(viewpoint_cam, gaussians, pipe, background, override_color=rgb_precomp_attr)
            attr_rendered = render_pkg_attr["render"]
            # loss_attrs[attr] += lambda_attr * first_order_edge_aware_loss(attr_rendered * mask, gt_image)
            loss_attrs[attr] += lambda_attr * tv_loss(attr_rendered)

        ### Photometric loss
        I_a, I_d, I_s, L_rgb, L_intensity = gaussians.compute_gaussian_rgb(light_dir, light_color, light_intensity, light_ambient, normal_vectors, viewpoint_cam, return_separate=True)

        if iteration <= args.enable_specular_from:
            rgb_precomp_unshadowed = torch.clamp((I_a + I_d), 0., 1.)
            loss_specular = 0.
        else:
            rgb_precomp_unshadowed = torch.clamp((I_a + I_d + I_s), 0., 1.)
            # --- Specular regularization
            # loss_specular = opt.lambda_specular_regularization * light_intensity.mean()       # l1 reg
            loss_specular = opt.lambda_specular_regularization * (gaussians.get_specular**2).mean()    # l2 reg
        render_pkg = render(viewpoint_cam, gaussians, pipe, background, override_color=rgb_precomp_unshadowed)
        image_rendered = render_pkg["render"]
        viewspace_point_tensor_unshadowed, visibility_filter, radii = render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        # Ll1 = l1_loss(image_rendered, gt_image, mask=mask)
        # L1_image_loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image_rendered, gt_image, mask=mask))
        Ll1 = l1_loss(image_rendered, gt_image, mask=mask)
        L1_image_loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image_rendered, gt_image, mask=mask))
        L1_image_loss *= unshadowed_image_loss_lambda

        loss_sky_mean = 0
        # if opt.lambda_sky_mean > 0:
        #     num_sky_pixels = mask_sky.sum()
        #     # Only compute loss if there are sky pixels
        #     if num_sky_pixels > 0:
        #         loss_sky_mean += l1_loss(image_rendered, gt_image, mask=mask_sky)
        #         blurred_rendered = sky_blur_transform(image_rendered)
        #         blurred_gt = sky_blur_transform(gt_image)
        #         # loss_sky_mean += l1_loss(blurred_rendered, blurred_gt, mask=mask_sky) * opt.lambda_sky_mean

        #         # grad_y = torch.abs(image_rendered[:, 1:, :] - image_rendered[:, :-1, :])
        #         # grad_x = torch.abs(image_rendered[:, :, 1:] - image_rendered[:, :, :-1])
        #         # mask_y = mask_sky[:, 1:, :] * mask_sky[:, :-1, :]
        #         # mask_x = mask_sky[:, :, 1:] * mask_sky[:, :, :-1]
        #         # loss_y = (grad_y * mask_y).sum() / (mask_y.sum() + 1e-6)
        #         # loss_x = (grad_x * mask_x).sum() / (mask_x.sum() + 1e-6)
        #         # loss_sky_mean += (loss_y + loss_x) * (1 - opt.lambda_sky_mean)
        #     loss_sky_mean *=  (1.0 - opt.lambda_dssim) * unshadowed_image_loss_lambda
        
        # --- Color Prior --- #
        loss_diffuse = diffuse_rgb_loss(gaussians.get_diffuse, gaussians.get_ambient.detach()) * opt.lambda_diffuse_rgb_loss         # loss
        # loss_ambient = opt.lambda_ambient_coef_regularization * (gaussians.get_ambient ** 2).sum(dim=1).mean()      # l2 reg
        # loss_ambient = opt.lambda_ambient * ((gaussians.get_ambient * light_ambient) ** 2).sum(dim=1).mean()      # l2 reg
        loss_ambient = opt.lambda_ambient * (I_a ** 2).sum(dim=1).mean()      # l2 reg
        # print(gaussians.get_ambient.sum(dim=1).mean().item(), (gaussians.get_ambient ** 2).sum(dim=1).mean())
        view_normal = render_pkg["view_normal"] * 0.5 + 0.5
        if dataset.load_normal:
            gt_normal = viewpoint_cam.normals
            gt_sky_masks = viewpoint_cam.sky_masks

            mask_scene = torch.clamp(mask * (1 - gt_sky_masks), max=1)          # used for scene normals
            # mask_scene = mask * (1 - gt_sky_masks)
            mask_sky = gt_sky_masks
            loss_prior_normal = opt.lambda_normal_prior * l1_loss(view_normal, gt_normal, mask=mask_scene)
            loss_prior_normal_sky = opt.lambda_sky_normal * sky_normal_smoothness_loss(view_normal, sky_mask=mask_sky, loss_type="l1")
        else:
            loss_prior_normal = loss_prior_normal_sky = 0

        ### Sparsity Constraint
        # clamp: a light whose softplus intensity underflows to exactly 0 gave 0/0 = NaN here (L_rgb is 0 too), which poisoned the LEM
        L_rgb_true = L_rgb / L_intensity.unsqueeze(1).clamp_min(1e-8)
        mean_color = L_rgb_true.squeeze(0).mean(dim=0, keepdim=True)
        loss_sparsity = opt.lambda_light_sparsity * ((L_rgb_true.squeeze(0) - mean_color)**2).mean()

        z = light_dir[:, 1]  # Z-axis component
        # loss_direction = opt.lambda_direction * F.relu(-z).mean()
        loss_direction = opt.lambda_direction * F.relu(z).mean()        ### reverse-direction ver

        loss_white = opt.lambda_light_white * ((L_rgb_true - torch.ones_like(L_rgb_true))**2).mean()
        
        # 2DGS original regularization
        if lambda_normal>0 or lambda_dist>0:
            rend_dist = render_pkg["rend_dist"]*mask
            rend_normal  = render_pkg['rend_normal']*mask
            surf_normal = render_pkg['surf_normal']*mask
            normal_error = (1 - (rend_normal * surf_normal).sum(dim=0))[None]
            normal_loss = lambda_normal * (normal_error).mean()
            dist_loss = lambda_dist * (rend_dist).mean()     
        else:
            normal_loss, dist_loss = torch.tensor(0), torch.tensor(0)
        
        # total_loss = unshadowed_image_loss + shadowed_image_loss + dist_loss + normal_loss + shadow_loss + sh_gauss_loss + sh_env_loss + consistency_loss

        loss_prior_normal *= unshadowed_image_loss_lambda
        loss_prior_normal_sky *= unshadowed_image_loss_lambda

        total_loss = L1_image_loss + dist_loss + normal_loss
        total_loss += loss_sky_mean
        total_loss += loss_diffuse
        total_loss += loss_ambient
        total_loss += sum(loss_attrs.values())
        total_loss += loss_prior_normal
        total_loss += loss_sparsity
        total_loss += loss_direction
        total_loss += loss_white
        total_loss += loss_specular
        # total_loss += loss_ambient_light
        total_loss += loss_prior_normal_sky
        total_loss += loss_sky_consistency
        if opt.lambda_ambient_neg > 0 and light_ambient.shape[0] > 1:
            amb_sphere = ambient_sh_basis(fibonacci_dirs(64, light_ambient.device), int(round(light_ambient.shape[0] ** 0.5)) - 1) @ light_ambient
            total_loss += opt.lambda_ambient_neg * torch.relu(-amb_sphere).mean()

        total_loss.backward()
        iter_end.record()
        torch.cuda.synchronize()

        with torch.no_grad():

            if iteration % 10 == 0:
                loss_dict = {
                    "L1": f"{L1_image_loss:.{4}f}",
                    "AmP": f"{loss_ambient:.{4}f}",
                    "DiffP": f"{loss_diffuse:.{4}f}",
                    # "Distort": f"{dist_loss:.{2}f}",
                    # "Nrm": f"{normal_loss:.{2}f}",
                    # "Sprst": f"{loss_sparsity:.{2}f}",
                    "NrmP": f"{loss_prior_normal:.{4}f}",
                    "NrmSky": f"{loss_prior_normal_sky:.{4}f}",
                    # "White": f"{loss_white:.{2}f}",
                    # "Spec": f"{loss_specular:.{2}f}",
                    # "AmbL": f"{loss_ambient_light:.{2}f}",
                    "Points": f"{len(gaussians.get_xyz)}"
                }
                for attr, loss in loss_attrs.items():
                    if loss > 0:
                        loss_dict[f"{attr}Smooth"] = f"{loss:.{4}f}"
                print(loss_dict)
                light_ambient_np = np.array(light_ambient.detach().cpu())
                ambient_coef_np = np.array(gaussians.get_ambient.detach().cpu())
                diffuse_coef_np = np.array(gaussians.get_diffuse.detach().cpu())
                specular_coef_np = np.array(gaussians.get_specular.detach().cpu())
                print(f"[TRAIN] Light {light_ambient_np.round(2)} - Amb {ambient_coef_np.mean(axis=0).round(2)} - Diff {diffuse_coef_np.mean(axis=0).round(2)} - Spec {specular_coef_np.mean(axis=0).round(2)}")
                # print(f"[TRAIN] L1 loss: {L1_image_loss.item()} \t {L1_image_loss:.{4}f} \t {loss_dict[""]}")
                progress_bar.update(10)
            
            # if iteration % 500 == 0 and debug_cam and dataset.load_normal:
            #     pkg = render(debug_cam, gaussians, pipe, background, override_color=rgb_precomp_unshadowed.detach())
            #     debug_world = pkg["rend_normal"] * 0.5 + 0.5
            #     debug_view = pkg["view_normal"] * 0.5 + 0.5
            #     debug_gt = debug_cam.normals
            #     debug_rgb = pkg["render"]
                
            #     # _, rend_mag, gt_mag = gradient_loss(view_normal, gt_normal, mask=mask, loss_type="L1", return_grad=True)
                
            #     out_dir = Path(f"debug/{scene.model_path}")
            #     out_dir.mkdir(parents=True, exist_ok=True)
                
            #     combined_rendering = torch.cat((debug_rgb, debug_world, debug_view, debug_gt), 2).detach()
            #     torchvision.utils.save_image(combined_rendering, out_dir / f"{iteration}_normal.png")
            #     # combined_rendering = torch.cat((rend_mag, gt_mag), 2).detach()
            #     # torchvision.utils.save_image(combined_rendering, out_dir / f"{iteration}_grad.png")
            
            if iteration % 100 == 0:
                out_dir = Path(f"debug/{scene.model_path}")
                out_dir.mkdir(parents=True, exist_ok=True)

                pkg = render(viewpoint_cam, gaussians, pipe, background, override_color=rgb_precomp_unshadowed.detach())
                normal_world = pkg["rend_normal"] * 0.5 + 0.5
                normal_view = pkg["view_normal"] * 0.5 + 0.5
                rendered_rgb = pkg["render"]

                render_pkg = render(viewpoint_cam, gaussians, pipe, background, override_color=torch.clamp(I_a, 0.0, 1.0))
                rendered_ambient = render_pkg["render"]
                render_pkg = render(viewpoint_cam, gaussians, pipe, background, override_color=torch.clamp(gaussians.get_ambient, 0.0, 1.0))
                rendered_ambient_coef = render_pkg["render"]

                render_pkg = render(viewpoint_cam, gaussians, pipe, background, override_color=torch.clamp(I_d, 0.0, 1.0))
                rendered_diffuse = render_pkg["render"]
                render_pkg = render(viewpoint_cam, gaussians, pipe, background, override_color=torch.clamp(gaussians.get_diffuse, 0.0, 1.0))
                rendered_diffuse_coef = render_pkg["render"]

                render_pkg = render(viewpoint_cam, gaussians, pipe, background, override_color=torch.clamp(I_s.repeat(1, 3), 0.0, 1.0))
                rendered_specular = render_pkg["render"]
                render_pkg = render(viewpoint_cam, gaussians, pipe, background, override_color=torch.clamp(gaussians.get_specular.repeat(1, 3), 0.0, 1.0))
                rendered_specular_coef = render_pkg["render"]

                # Row 1: GT | Reconstructed | Normal
                row1 = torch.cat((viewpoint_cam.original_image, rendered_rgb, normal_view), dim=2)

                # Row 2: Ambient Coef | Diffuse Coef | Specular Coef
                row2 = torch.cat((rendered_ambient_coef, rendered_diffuse_coef, rendered_specular_coef), dim=2)

                # Row 3: Ambient Image | Diffuse Image | Specular Image
                row3 = torch.cat((rendered_ambient, rendered_diffuse, rendered_specular), dim=2)

                combined_rendering = torch.cat((row1, row2, row3), dim=1).detach()
                torchvision.utils.save_image(combined_rendering, out_dir / f"{iteration}_grid.png")


            if iteration == opt.iterations:
                progress_bar.close()
            
            # psnr_metric = training_report(tb_writer, iteration, Ll1_unshadowed, Ll1_shadowed, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background), 
            #                               appearance_lut=appearance_lut, source_path=dataset.source_path)
            # psnr_metric = training_report(tb_writer, iteration, Ll1, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background), 
            #                               appearance_lut=appearance_lut, source_path=dataset.source_path, viewpoint_camera=viewpoint_cam)
            
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)


            # Densification
            if iteration < opt.densify_until_iter and (iteration<opt.warmup or iteration>opt.start_shadowed):
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                if iteration > opt.start_shadowed:
                    gradient_stats = viewspace_point_tensor_unshadowed.grad + viewspace_point_tensor_shadowed.grad
                else:
                    gradient_stats = viewspace_point_tensor_unshadowed.grad
                gaussians.add_densification_stats(gradient_stats, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, opt.opacity_cull, scene.cameras_extent, size_threshold)
                
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            
            # update lrs
            if iteration>opt.warmup and iteration<=opt.start_shadowed:
                for param_group in gaussians.optimizer_env.param_groups:
                    param_group['lr'] = 0.0
                for param_group in gaussians.optimizer.param_groups:
                    if "rotation" in param_group["name"]:
                        param_group['lr'] = 0.0
            
            if iteration>opt.start_shadowed:
                for param_group in gaussians.optimizer_env.param_groups:
                    if param_group["name"] == "mlp":
                        param_group['lr'] = opt.mlp_lr/ opt.mlp_lr_final_ratio
                    if param_group["name"] == "embedding":
                        param_group['lr'] = opt.embedding_lr/ opt.embedding_lr_final_ratio
                    if param_group["name"] == "env_params_lr":
                        param_group['lr'] = opt.env_lr
                
                for param_group in gaussians.optimizer.param_groups:
                    if param_group["name"] == "rotation":
                        param_group['lr'] = opt.rotation_lr

            #optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)
                gaussians.optimizer_env.step()
                gaussians.optimizer_env.zero_grad(set_to_none = True)


            # save checkpoints
            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                scene.save(iteration)
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")
                if gaussians.with_mlp:
                    torch.save(gaussians.mlp.state_dict(), scene.model_path + "/chkpnt_mlp" + str(iteration) + ".pth")
                    # torch.save(gaussians.embedding.state_dict(), scene.model_path + "/chkpnt_embedding" + str(iteration) + ".pth")
                    torch.save(gaussians.optimizer_env.state_dict(), scene.model_path + "/chkpnt_optimizer_env" + str(iteration) + ".pth")
                else:
                    torch.save(gaussians.env_params.state_dict(), scene.model_path + "/chkpnt_env" + str(iteration) + ".pth")
                    torch.save(gaussians.optimizer_env.state_dict(), scene.model_path + "/chkpnt_optimizer_env" + str(iteration) + ".pth")



if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    iter_list = [30000] #[1000, 5000, *list(range(10000, 1000001, 10000))]
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=iter_list)
    parser.add_argument("--save_iterations", nargs="+", type=int, default=iter_list)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=iter_list)
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--seed", type=int, default=0, help="RNG seed (0 = original behaviour)")
    args = parser.parse_args(sys.argv[1:])

    args.save_iterations.append(args.iterations)
    args.checkpoint_iterations.append(args.iterations)
    args.test_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)
    if args.seed != 0:   # safe_state always seeds with 0; re-seed for repeated runs
        import random as _random, numpy as _np
        _random.seed(args.seed); _np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
        print(f"[seed] {args.seed}")

    # Start GUI server, configure and run training
    # network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint)

    # All done
    print("\nTraining complete.")