# -*- coding: utf-8 -*-
"""
Memory-safe rewrite:
- Stream frames directly to video writers (no giant Python lists)
- Fix indexing bug: use `light_dirs.shape[0]`
- Avoid `eval(component)`; select tensors explicitly
- Keep matplotlib streaming for vector video (no in-memory list)
- Light GPU hygiene between long loops
"""

import os
import json
from os import makedirs
from pathlib import Path

import cv2
import imageio
import numpy as np
import torch
import torch.nn.functional as F
from argparse import ArgumentParser
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt
from copy import deepcopy

from scene import Scene
from gaussian_renderer import render, GaussianModel
from utils.general_utils import safe_state
from arguments import ModelParams, PipelineParams, get_combined_args
from utils.normal_utils import compute_normal_world_space

from train import get_transform
from PIL import Image
from pathlib import Path

# ---------------------------
# Video streaming helpers
# ---------------------------

def open_writers_per_camera(render_path: str, cam_count: int, light_idx: int):
    """Open one video writer per camera, return list[imageio.Writer]."""
    writers = []
    for cam_idx in range(cam_count):
        out = os.path.join(render_path, f"light{light_idx}_campos{cam_idx}.mp4")
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        writers.append(imageio.get_writer(out, fps=15))
    return writers


def close_writers(writers):
    for w in writers:
        try:
            w.close()
        except Exception:
            pass


def write_vector_video_stream(vector_generator, color_generator, output_path: str, fps: int = 60):
    """Stream 3D quiver frames to a video without keeping them in RAM."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(output_path, fps=fps)
    try:
        elev, azim = 0, 0
        for vecs_t, cols_t in zip(vector_generator, color_generator):
            # vecs_t: (N, 3) on CPU numpy or tensor
            if isinstance(vecs_t, torch.Tensor):
                vecs = vecs_t.detach().cpu().numpy()
            else:
                vecs = np.asarray(vecs_t)
            # vecs = vecs / np.linalg.norm(vecs, axis=0, keepdims=True)

            if isinstance(cols_t, torch.Tensor):
                colors = cols_t.detach().cpu()
            else:
                colors = torch.as_tensor(cols_t)
            colors = F.normalize(colors, dim=-1).clamp(0, 1).cpu().numpy()

            N = vecs.shape[0]
            origin = np.zeros((N, 3))

            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
            ax.set_xlim([-1.0, 1.0])
            ax.set_ylim([-1.0, 1.0])
            ax.set_zlim([-1.0, 1.0])
            ax.view_init(elev=elev, azim=azim)
            ax.quiver(origin[:, 0], origin[:, 1], origin[:, 2], vecs[:, 0], vecs[:, 1], vecs[:, 2], color=colors, normalize=False)

            fig.canvas.draw()
            image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            writer.append_data(image)
            plt.close(fig)
    finally:
        writer.close()


# ---------------------------
# Visualization tools
# ---------------------------

def add_gaussian_arrow(gaussians, light_dirs, light_colors, pts_colors):
    """
    This function visualizes the direction of light vectors.
    Add more Gaussians to the scene to create the arrow shape.
    Gaussians will be added from the center of the scene to the directions of light dirs.
    Arrow heads from the outer to the center of the scene.
    """
    scale_factor = 1.0
    num_segments = 80        # shaft length per arrow
    head_segments = 12       # layers in the arrow head (along axis)
    head_radial = 10         # number of points around circumference per head layer
    head_width = 0.08        # maximum radius of head at base (in scene units)

    device = gaussians.get_xyz.device
    dtype = gaussians.get_xyz.dtype

    arrow_dir = -light_dirs.view(-1, 3).to(device=device, dtype=dtype)  # reversed to point toward center
    arrow_dir = arrow_dir / (arrow_dir.norm(dim=1, keepdim=True) + 1e-8)
    n = arrow_dir.shape[0]

    scene_center = gaussians.get_xyz.mean(dim=0).to(device=device, dtype=dtype)

    # Define arrow tip at scene center
    arrow_tip = scene_center[None, :]                      # [n,3]

    # Define shaft start (back of the arrow) along -arrow_dir
    shaft_start = arrow_tip - arrow_dir * scale_factor      # [n,3]

    # ---------- Shaft points ----------
    t_shaft = torch.linspace(0.0, 1.0, num_segments, device=device, dtype=dtype)  # [num_segments]
    shaft_points = shaft_start[:, None, :] + t_shaft[None, :, None] * (arrow_tip[:, None, :] - shaft_start[:, None, :])
    # [n, num_segments, 3]

    # ---------- Head points (filled cone) ----------
    head_length = scale_factor * (head_segments / float(num_segments + head_segments))
    head_start = arrow_tip - arrow_dir * head_length  # base of head
    t_head = torch.linspace(0.0, 1.0, head_segments, device=device, dtype=dtype)

    # Perpendicular basis vectors
    ref_x = torch.tensor([1.0,0.0,0.0], device=device, dtype=dtype).unsqueeze(0).expand(n,3)
    perp1 = torch.cross(arrow_dir, ref_x, dim=1)
    mask = perp1.norm(dim=1) < 1e-6
    if mask.any():
        ref_y = torch.tensor([0.0,1.0,0.0], device=device, dtype=dtype).unsqueeze(0).expand(n,3)
        perp1[mask] = torch.cross(arrow_dir[mask], ref_y[mask], dim=1)
    perp1 = perp1 / (perp1.norm(dim=1, keepdim=True)+1e-8)
    perp2 = torch.cross(arrow_dir, perp1, dim=1)
    perp2 = perp2 / (perp2.norm(dim=1, keepdim=True)+1e-8)

    # Base positions of head
    base_positions = head_start[:, None, :] + t_head[None, :, None] * (arrow_tip[:, None, :] - head_start[:, None, :])  # [n, head_segments, 3]

    # Radial circle offsets
    angles = torch.linspace(0.0, 2*torch.pi, head_radial, device=device, dtype=dtype)
    cos_a = torch.cos(angles)[None, None, :, None]
    sin_a = torch.sin(angles)[None, None, :, None]
    radii = (head_width * (1.0 - t_head))[None, :, None, None]
    p1 = perp1[:, None, None, :]
    p2 = perp2[:, None, None, :]
    offsets = radii * (p1 * cos_a + p2 * sin_a)
    head_points = base_positions[:, :, None, :] + offsets  # [n, head_segments, head_radial, 3]

    # Flatten shaft + head
    shaft_flat = shaft_points.reshape(-1,3)
    head_flat = head_points.reshape(-1,3)
    arrow_points = torch.cat([shaft_flat, head_flat], dim=0)
    new_pts = arrow_points.shape[0]

    # make modifications from here
    gaussians_temp = deepcopy(gaussians)
    gaussians_temp._xyz = torch.cat([gaussians_temp._xyz, arrow_points.to(gaussians_temp._xyz)], dim=0)
    gaussians_temp._scaling = torch.cat([gaussians_temp._scaling, torch.ones_like(gaussians_temp._scaling)[:new_pts].to(gaussians_temp._xyz) * gaussians_temp._scaling.mean(dim=0) * 2.0], dim=0)
    gaussians_temp._rotation = torch.cat([gaussians_temp._rotation, torch.ones_like(gaussians_temp._rotation)[:new_pts].to(gaussians_temp._xyz) * gaussians_temp._rotation.mean(dim=0)], dim=0)   
    gaussians_temp._opacity = torch.cat([gaussians_temp._opacity, torch.ones_like(gaussians_temp._opacity)[:new_pts].to(gaussians_temp._xyz) * gaussians_temp._opacity.mean(dim=0)], dim=0)
    arrow_color = torch.tensor([[1.0, 0.0, 0.0]]).to(gaussians_temp._xyz)
    arrow_color = arrow_color.repeat(new_pts, 1)
    pts_colors = torch.cat([pts_colors, arrow_color], dim=0)

    return gaussians_temp, pts_colors



# ---------------------------
# Math helpers
# ---------------------------

def rotate_light_direction(light_dirs: torch.Tensor, angles: tuple[float, float, float], order: str = "xyz") -> torch.Tensor:
    """Rotate (N,3) light direction vectors by Euler angles in radians; returns unit vectors."""
    assert light_dirs.shape[-1] == 3, "Each light_dir should be (..., 3)"
    light_np = light_dirs.detach().cpu().numpy()  # (N, 3)
    rot = R.from_euler(order, angles, degrees=False)
    rotated_np = rot.apply(light_np)
    rotated_np /= np.linalg.norm(rotated_np, axis=1, keepdims=True)
    return torch.tensor(rotated_np, dtype=light_dirs.dtype, device=light_dirs.device)


# ---------------------------
# Main rendering logic (streaming)
# ---------------------------

def render_set(dataset: ModelParams, iteration: int, pipeline: PipelineParams, viewpoints):
    dataset.load_normal = False
    with torch.no_grad():
        dataset.eval = False
        gaussians = GaussianModel(
            dataset.sh_degree,dataset.with_mlp, dataset.mlp_W, dataset.mlp_D, dataset.N_a, 
            dataset.N_light, encoder_args=dataset.encoder_args, projection_dim=dataset.projection_dim,
        ambient_sh_degree=getattr(dataset, 'ambient_sh_degree', 0),
        light_frame=getattr(dataset, 'light_frame', 'camera'), encoder_pool=getattr(dataset, 'encoder_pool', 'avg'),
        encoder_sky_mask=getattr(dataset, 'encoder_sky_mask', False), ambient_mode=getattr(dataset, 'ambient_mode', 'relu'),
        vgg_layer=getattr(dataset, 'vgg_layer', 'relu5_1'), spatial_thumb=not getattr(dataset, 'spatial_no_thumb', False), spatial_grid=getattr(dataset, 'spatial_grid', 4)
        )
        scene = Scene(dataset, gaussians, load_iteration=iteration)

        content_tf = get_transform(train=False)

        if gaussians.with_mlp:
            gaussians.mlp.eval()
            # gaussians.embedding.eval()

        with open(os.path.join(dataset.model_path, "appearance_lut.json")) as handle:
            appearance_lut = json.loads(handle.read())

        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        cameras_tmp = scene.getTrainCameras()
        cameras = [c for c in cameras_tmp if any(n in c.image_name for n in viewpoints)]
        assert len(cameras) > 0

        # Gather light parameters per camera
        light_list = []
        for c in cameras:
            light_dir_, light_color_, light_intensity_, light_ambient_ = gaussians.compute_sun_params(content_tf(c.original_image), c)
            for i in range(light_dir_.shape[0]):
                print(f"---> {i} {light_color_[i]} \t {light_intensity_[i]}")
            light_list.append((light_dir_.cpu(), light_color_.cpu(), light_intensity_.cpu(), light_ambient_.cpu(), c.image_name))

        interp_steps = 90
        line_points = np.linspace(0, 1, interp_steps)
        interp_angle = np.interp(line_points, [0, 1], [0, 2 * np.pi])

        # Only y-axis rotation per original code
        axes_to_rotate = [1]
        # axes_to_rotate = [0, 2]

        for axis in axes_to_rotate:
            for light_idx, (light_dirs, light_colors, light_intensities, light_ambients, img_name) in enumerate(light_list):
                # Fixed per-light videos per component per camera
                
                render_path = os.path.join(
                    dataset.model_path,
                    "rotate_env_map",
                    f"ours_{scene.loaded_iter}",
                    f"renders_axis{axis}"
                )
                makedirs(render_path, exist_ok=True)

                # For each component, open writers per camera and stream frames
                writers = open_writers_per_camera(render_path, len(cameras), light_idx)
                try:
                    for step_i, angle in enumerate(tqdm(interp_angle, desc=f"Rotating light {light_idx})")):
                        angle_vec = [0.0, 0.0, 0.0]
                        angle_vec[axis] = float(angle)

                        # Rotate light dir on CUDA once per frame
                        rotated_dirs = rotate_light_direction(light_dirs.cuda(), tuple(angle_vec), order="xyz").unsqueeze(0)
                        light_colors = light_colors.cuda()
                        light_intensities = light_intensities.cuda()
                        light_ambients = light_ambients.cuda()

                        for cam_idx, view in enumerate(cameras):
                            quaternions = gaussians.get_rotation
                            scales = gaussians.get_scaling
                            normal_vectors, multiplier = compute_normal_world_space(
                                quaternions, scales, view.world_view_transform, gaussians.get_xyz
                            )

                            # Compute separated lighting terms
                            amb, diff, spec, out_lc, out_li = gaussians.compute_gaussian_rgb(
                                rotated_dirs, light_colors, light_intensities, light_ambients, normal_vectors, view, return_separate=True
                            )
                            irradiance = amb + diff + spec
                            irradiance = torch.clamp(irradiance, 0., 1.)

                            # gaussians_temp, override = add_gaussian_arrow(gaussians, rotated_dirs, light_colors, pts_colors=irradiance)
                            # frame = render(view, gaussians_temp, pipeline, background, override_color=override)["render"]

                            frame = render(view, gaussians, pipeline, background, override_color=irradiance)["render"]
                            frame = (frame.permute(1, 2, 0).clamp(0, 1).detach().cpu().numpy() * 255).astype(np.uint8)

                            # save_dir = f"frames/{light_idx}/{cam_idx}/"
                            save_dir = os.path.join(render_path, "frames", f"light{light_idx}_campos{cam_idx}")
                            Path(save_dir).mkdir(exist_ok=True, parents=True)
                            img = Image.fromarray(frame)
                            img.save(os.path.join(save_dir, f"step_{step_i}.png"))
                            
                            ### Save frame
                            writers[cam_idx].append_data(frame)

                        # GPU hygiene: free temps (don’t overuse empty_cache)
                        # del rotated_dir, light_color, light_intensity_torch
                        torch.cuda.empty_cache()
                finally:
                    close_writers(writers)

                # 3D vector video (streamed)
                vec_video_path = os.path.join(render_path, f"light{light_idx}_campos{len(cameras)-1}-v.mp4")

                def vec_gen():
                    for angle in interp_angle:
                        ang = [0.0, 0.0, 0.0]
                        ang[axis] = float(angle)
                        yield rotate_light_direction(light_dirs, tuple(ang), order="xyz").cpu().numpy()

                def col_gen():
                    # keep same color per frame; iterator must yield same length as vec_gen
                    for _ in interp_angle:
                        yield light_colors

                write_vector_video_stream(vec_gen(), col_gen(), vec_video_path, fps=60)

                # clean CPU tensors per light idx
                # del base_light_dir, base_light_color, base_light_intensity

        # End loops


# ---------------------------
# Entry point
# ---------------------------
if __name__ == "__main__":
    parser = ArgumentParser(description="Testing script parameters (streaming rewrite)")
    model = ModelParams(parser)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--viewpoints", type=str, nargs='+', required=True, help="List of image names (e.g., IMAGE1.JPG IMAGE2.JPG)")

    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)
    render_set(model.extract(args), args.iteration, pipeline.extract(args), args.viewpoints)
