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
import torch.nn.functional as F
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
# from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation
from scene.mlp import MLP
from utils.sh_utils import *
from collections import OrderedDict

from scipy.spatial import KDTree
import scene.feature_extractor as FE

def distCUDA2(points):
    points_np = points.detach().cpu().float().numpy()
    dists, inds = KDTree(points_np).query(points_np, k=4)
    meanDists = (dists[:, 1:] ** 2).mean(1)
    return torch.tensor(meanDists, dtype=points.dtype, device=points.device)

class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.rotation_activation = torch.nn.functional.normalize
        if self.with_mlp:
            self.setup_mlp()
        else:
            self.setup_env_params()


    def __init__(self, sh_degree : int, with_mlp: bool=False, mlp_W=128, mlp_D=4, N_a=32, N_light=1, 
                 encoder_args=None,
                 projection_dim=None, ambient_sh_degree=0, light_frame="camera", encoder_pool="avg", encoder_sky_mask=False, ambient_mode="relu",
                 vgg_layer="relu5_1", spatial_thumb=True, spatial_grid=4):
        
        # We only implement deg 2 for SH_gauss and SH_env. 
        # More on environment map degree: https://cseweb.ucsd.edu/~ravir/papers/envmap/envmap.pdf 
        assert sh_degree == 2

        self.active_sh_degree = sh_degree
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._features_dc_positive = torch.empty(0)
        self._features_rest_positive = torch.empty(0)
        self._features_dc_negative = torch.empty(0)
        self._features_rest_negative = torch.empty(0)
        self._ambient_coef = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.with_mlp = with_mlp
        self.mlp_W = mlp_W
        self.mlp_D = mlp_D
        self.N_a = N_a
        self.N_light = N_light
        self.projection_dim = projection_dim
        self.ambient_sh_degree = ambient_sh_degree
        assert light_frame in ("world", "camera") and encoder_pool in ("avg", "spatial")
        self.light_frame = light_frame
        self.encoder_pool = encoder_pool
        self.encoder_sky_mask = encoder_sky_mask
        self.vgg_layer, self.spatial_thumb, self.spatial_grid = vgg_layer, spatial_thumb, spatial_grid
        assert ambient_mode in ("relu", "pos1", "irr")
        self.ambient_mode = ambient_mode

        # Ambient/diffuse/specular decomposition params
        self._diffuse_coef = torch.empty(0)
        self._specular_coef = torch.empty(0)
        self.cos_p = 100
        
        self.encoder_args = encoder_args
        
        assert projection_dim != 0
        assert encoder_args is not None
        # self.encoder = encoder
        # assert encoder == None, "Encoder cannot be None, please use a model for encoder"

        self.setup_functions()

    def setup_mlp(self):
        self.encoder = FE.load_model(self.encoder_args, spatial=self.encoder_pool == "spatial", layer=self.vgg_layer).cuda()
        # self.precomputed_features = {k: v.cuda() for k, v in features.items()}
        
        self.mlp = MLP(self.mlp_W, self.mlp_D, self.N_a, self.N_light, self.projection_dim, ambient_sh_degree=self.ambient_sh_degree, encoder_pool=self.encoder_pool,
                       spatial_thumb=self.spatial_thumb, spatial_grid=self.spatial_grid).cuda()
        
        self.correct_gaussians_with_mlp = False
    
    def setup_env_params(self):
        # init values from osr
        self.env_params = nn.ParameterDict(OrderedDict(
            [(str(x), nn.Parameter(
                torch.tensor([
                    #version of osr default map, rotated
                    [ 2.9861000e+00,  3.4646001e+00,  3.9559000e+00],
                    [ 8.2520002e-01,  5.2737999e-01,  9.7384997e-02],
                    [ 1.0013000e-01, -6.7589000e-02, -3.1161001e-01],
                    [ 2.2311001e-03,  4.3553002e-03,  4.9501001e-03],
                    [-6.5793000e-02, -4.3269999e-02,  1.7002000e-01],
                    [-1.1078000e-01,  6.0607001e-02,  1.9541000e-01],
                    [-3.3267748e-01, -4.2370442e-01, -4.7939608e-01],
                    [-6.4355000e-03,  9.7476002e-03, -2.3863001e-02],
                    [-7.2156233e-01, -6.4352357e-01, -3.7317836e-01]
            ],dtype=torch.float32).T

            
            )) for x in range(1700)])).cuda() 
        

    def capture(self): #MLP and embedding saved separately. 
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc_positive,
            self._features_rest_positive,
            self._features_dc_negative,
            self._features_rest_negative,
            self._ambient_coef,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
            self._diffuse_coef,
            self._specular_coef,
        )
    
    def restore(self, model_args, training_args):
        (
            self.active_sh_degree, 
            self._xyz, 
            self._features_dc_positive,
            self._features_rest_positive,
            self._features_dc_negative,
            self._features_rest_negative,
            self._ambient_coef,
            self._scaling, 
            self._rotation, 
            self._opacity,
            self.max_radii2D, 
            xyz_gradient_accum, 
            denom,
            opt_dict, 
            self.spatial_lr_scale,
            self._diffuse_coef,
            self._specular_coef,
        ) = model_args
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        for g in opt_dict["param_groups"]:  # checkpoint saved before the albedo -> ambient_coef rename
            if g.get("name") == "albedo":
                g["name"] = "ambient_coef"
        self.optimizer.load_state_dict(opt_dict)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    # @property
    def get_features(self, multiplier):
        """2DGS flips Gaussians to always face the camera by multiplying their normals by 1 or -1. 
        For each Gaussian, two sets of SH_gauss are kept based on the normal direction:
        one for the default direction and another for the opposite direction."""
       
        features_dc_pos = self._features_dc_positive
        features_rest_pos = self._features_rest_positive
        features_positive = torch.cat((features_dc_pos, features_rest_pos), dim=1)

        features_dc_neg = self._features_dc_negative
        features_rest_neg = self._features_rest_negative
        features_negative = torch.cat((features_dc_neg, features_rest_neg), dim=1)
        mask = multiplier == 1
        # Select features based on the mask
        features = torch.where(mask.view(-1,1,1), features_positive, features_negative)
        return features
    
    # @property
    # def get_ambient(self):
    #     return torch.clamp(SH2RGB(self._ambient_coef), 0.0)

    @property
    def get_ambient(self):
        return torch.clamp(self._ambient_coef, 0.0)
    
    @property
    def get_diffuse(self):
        return torch.clamp(self._diffuse_coef, 0.0)
    
    @property
    def get_specular(self):
        return torch.clamp(self._specular_coef, 0.0)
        # return F.sigmoid(self._specular_coef)
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    @torch.no_grad
    def compute_embedding(self, image):
        if self.encoder_pool == "spatial":
            fmap = self.encoder(image.unsqueeze(0) if image.dim() == 3 else image)        # (1, N_a, h, w)
            fmap = torch.nn.functional.adaptive_avg_pool2d(fmap, (16, 16))
            img = image.unsqueeze(0) if image.dim() == 3 else image
            thumb = torch.nn.functional.adaptive_avg_pool2d(img, (16, 16))               # (1, 3, 16, 16)
            if not self.spatial_thumb:
                return fmap
            return torch.cat([fmap, thumb], dim=1)                                        # (1, N_a + 3, 16, 16)
        feats = self.encoder(image).squeeze().unsqueeze(0)      # shape (1, N_a)
        return feats
    
        
    def compute_gaussian_rgb(self, light_dir, light_color, light_intensity, light_ambient, normal_vectors, viewpoint_camera, return_separate=False):
        return eval_directional_light_GSPhong(normal_vectors, viewpoint_camera, light_dir, light_color, light_intensity, light_ambient, self, return_separate)

    def shape_ambient_sh(self, c):
        """c: [(L+1)^2, 3] raw SH ambient coefficients (row 0 = sigmoid mean ambient). Basis is normalised so row 0 is the mean."""
        if self.ambient_mode == "pos1":
            assert c.shape[0] == 4, "ambient_mode pos1 needs ambient_sh_degree 1"
            a, v = c[:1], c[1:]                                   # [1,3], [3 coeffs, 3 channels]
            nv = v.norm(dim=0, keepdim=True)
            b = a / np.sqrt(3) * v / (1 + nv)                     # |degree-1 part| = sqrt(3)|b| < a  ->  ambient > 0 everywhere
            return torch.cat([a, b], 0)
        if self.ambient_mode == "irr":
            w = torch.tensor([1.] + [2 / 3] * 3 + [1 / 4] * 5 + [0.] * 7, device=c.device)[:c.shape[0], None]
            return c * w                                          # cosine-lobe (irradiance) attenuation of higher bands
        return c

    def compute_sun_params(self, image, camera=None, aug_R=None):
        if self.with_mlp:
            if self.encoder_sky_mask:
                # black out the sky in the LEM input (sky_masks: sky = 1), as in the synthetic renders
                assert camera is not None and camera.sky_masks is not None, "encoder_sky_mask needs the camera with sky masks loaded"
                m = camera.sky_masks[:1].to(image.device).float()
                m = torch.nn.functional.interpolate(m[None], size=image.shape[-2:], mode="bilinear", align_corners=False)[0]
                image = image * (m < 0.5).float()
            light_dir, light_rgb, light_intensity, light_ambient = self.mlp(self.compute_embedding(image))
            if light_ambient.shape[0] > 1:
                light_ambient = self.shape_ambient_sh(light_ambient)
            if aug_R is not None:
                # LEM input was flipped/rotated in the image plane: lights in the augmented camera frame are d' = A d,
                # so map back with d = A^T d' (row vectors: d' @ A)
                assert self.light_frame == "camera", "LEM augmentation needs light_frame=camera"
                A = aug_R.to(light_dir.device, light_dir.dtype)
                light_dir = light_dir @ A
                if light_ambient.shape[0] > 1:
                    light_ambient = rotate_ambient_sh(light_ambient, A.T, int(round(light_ambient.shape[0] ** 0.5)) - 1)
            if self.light_frame == "camera":
                # LEM predicts directions in the COLMAP camera frame (x right, y down, z forward);
                # rotate to world: d_world = R_c2w d_cam, with R_c2w = world_view_transform[:3, :3]
                assert camera is not None, "light_frame=camera needs the camera of the input image"
                R_c2w = camera.world_view_transform[:3, :3].to(light_dir.device)
                light_dir = light_dir @ R_c2w.T
                if light_ambient.shape[0] > 1:      # SH ambient is predicted in the camera frame too
                    light_ambient = rotate_ambient_sh(light_ambient, R_c2w, int(round(light_ambient.shape[0] ** 0.5)) - 1)
            return light_dir, light_rgb, light_intensity, light_ambient
        else:
            raise NotImplementedError("Directly optimizing sun_params is not implemented. Please use 'with_mlp' to compute the sun embeddings using MLP")
    
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)


    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features_positive = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features_negative = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        # ambient_coef = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        ambient_coef = torch.tensor(np.asarray(pcd.colors)).float().cuda()

        # init SHgauss with 0.1
        features_positive[:, :3, 0 ] = 0.01
        features_positive[:, :3, 1:] = 0.01
        features_negative[:, :3, 0 ] = 0.01
        features_negative[:, :3, 1:] = 0.01

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 2)
        rots = torch.rand((fused_point_cloud.shape[0], 4), device="cuda")

        opacities = self.inverse_opacity_activation(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc_positive = nn.Parameter(features_positive[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest_positive = nn.Parameter(features_positive[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_dc_negative = nn.Parameter(features_negative[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest_negative = nn.Parameter(features_negative[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._ambient_coef = nn.Parameter(ambient_coef.requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        
        specular_coef = torch.zeros((fused_point_cloud.shape[0], 1)).float().cuda()
        diffuse_coef = ambient_coef.clone()
        self._specular_coef = nn.Parameter(specular_coef.requires_grad_(True))
        self._diffuse_coef = nn.Parameter(diffuse_coef.requires_grad_(True))

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc_positive], 'lr': training_args.feature_lr, "name": "f_dc_positive"},
            {'params': [self._features_rest_positive], 'lr': training_args.feature_lr / 1.0, "name": "f_rest_positive"},
            {'params': [self._features_dc_negative], 'lr': training_args.feature_lr, "name": "f_dc_negative"},
            {'params': [self._features_rest_negative], 'lr': training_args.feature_lr / 1.0, "name": "f_rest_negative"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"},
            {'params': [self._ambient_coef], 'lr': training_args.ambient_coef_lr, "name": "ambient_coef"},
            {'params': [self._diffuse_coef], 'lr': training_args.diffuse_lr, "name": "diffuse_coef"},
            {'params': [self._specular_coef], 'lr': training_args.specular_lr, "name": "specular_coef"},
       ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)

        if self.with_mlp:
            l_env = [
                # {'params': [*self.embedding.parameters()], 'lr': training_args.embedding_lr, "name": "embedding"},
                {'params': [*self.mlp.parameters()], 'lr': training_args.mlp_lr, "name": "mlp"},
            ]
        else:
            l_env = [{'params': [*self.env_params.parameters()], 'lr': training_args.env_lr, "name": "env_params_lr"},]
        
        self.optimizer_env = torch.optim.Adam(l_env, lr=0.0, eps=1e-15)
        print('Env optimizer has parameters: ', [p["name"] for p in self.optimizer_env.param_groups])

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr


    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc_positive.shape[1]*self._features_dc_positive.shape[2]):
            l.append('f_dc_positive_{}'.format(i))
        for i in range(self._features_rest_positive.shape[1]*self._features_rest_positive.shape[2]):
            l.append('f_rest_positive_{}'.format(i))
        for i in range(self._features_dc_negative.shape[1]*self._features_dc_negative.shape[2]):
            l.append('f_dc_negative_{}'.format(i))
        for i in range(self._features_rest_negative.shape[1]*self._features_rest_negative.shape[2]):
            l.append('f_rest_negative_{}'.format(i))
        for i in range(self._ambient_coef.shape[1]):
            l.append('ambient_coef_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        for i in range(self._diffuse_coef.shape[1]):
            l.append('diffuse_{}'.format(i))
        for i in range(self._specular_coef.shape[1]):
            l.append('specular_{}'.format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc_positive = self._features_dc_positive.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest_positive = self._features_rest_positive.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_dc_negative = self._features_dc_negative.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest_negative = self._features_rest_negative.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        ambient_coef = self._ambient_coef.detach().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()
        diffuse_coef = self._diffuse_coef.detach().cpu().numpy()
        specular_coef = self._specular_coef.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((
            xyz, normals, f_dc_positive, f_rest_positive, f_dc_negative, f_rest_negative, ambient_coef, opacities, scale, rotation, diffuse_coef, specular_coef
            ), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)


    def reset_opacity(self):
        opacities_new = self.inverse_opacity_activation(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def load_ply(self, path):
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc_positive = np.zeros((xyz.shape[0], 3, 1))
        features_dc_positive[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_positive_0"])
        features_dc_positive[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_positive_1"])
        features_dc_positive[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_positive_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_positive_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra_positive = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra_positive[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra_positive = features_extra_positive.reshape((features_extra_positive.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        features_dc_negative = np.zeros((xyz.shape[0], 3, 1))
        features_dc_negative[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_negative_0"])
        features_dc_negative[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_negative_1"])
        features_dc_negative[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_negative_2"])

        extra_f_names_negative = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_negative_")]
        extra_f_names_negative = sorted(extra_f_names_negative, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names_negative)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra_negative = np.zeros((xyz.shape[0], len(extra_f_names_negative)))
        for idx, attr_name in enumerate(extra_f_names_negative):
            features_extra_negative[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra_negative = features_extra_negative.reshape((features_extra_negative.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        ambient_coef_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("ambient_coef_")]
        if not ambient_coef_names:  # PLY saved before the albedo -> ambient_coef rename
            ambient_coef_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("albedo_")]
        ambient_coef_names = sorted(ambient_coef_names, key = lambda x: int(x.split('_')[-1]))
        ambient_coef = np.zeros((xyz.shape[0], len(ambient_coef_names)))
        for idx, attr_name in enumerate(ambient_coef_names):
            ambient_coef[:, idx] = np.asarray(plydata.elements[0][attr_name])

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])
        
        # diffuse_coef_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("diffuse")]
        diffuse_coefs = np.stack((np.asarray(plydata.elements[0]["diffuse_0"]),
                                np.asarray(plydata.elements[0]["diffuse_1"]),
                                np.asarray(plydata.elements[0]["diffuse_2"])),  axis=1)

        specular_coef_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("specular")]
        specular_coef_names = sorted(specular_coef_names, key = lambda x: int(x.split('_')[-1]))
        specular_coefs = np.zeros((xyz.shape[0], len(specular_coef_names)))
        for idx, attr_name in enumerate(specular_coef_names):
            specular_coefs[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc_positive = nn.Parameter(torch.tensor(features_dc_positive, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest_positive = nn.Parameter(torch.tensor(features_extra_positive, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_dc_negative = nn.Parameter(torch.tensor(features_dc_negative, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest_negative = nn.Parameter(torch.tensor(features_extra_negative, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._ambient_coef = nn.Parameter(torch.tensor(ambient_coef, dtype=torch.float, device="cuda").requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))
        self._diffuse_coef = nn.Parameter(torch.tensor(diffuse_coefs, dtype=torch.float, device="cuda").requires_grad_(True))
        self._specular_coef = nn.Parameter(torch.tensor(specular_coefs, dtype=torch.float, device="cuda").requires_grad_(True))

        self.active_sh_degree = self.max_sh_degree

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc_positive = optimizable_tensors["f_dc_positive"]
        self._features_rest_positive = optimizable_tensors["f_rest_positive"]
        self._features_dc_negative = optimizable_tensors["f_dc_negative"]
        self._features_rest_negative = optimizable_tensors["f_rest_negative"]
        self._opacity = optimizable_tensors["opacity"]
        self._ambient_coef = optimizable_tensors["ambient_coef"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        self._diffuse_coef = optimizable_tensors["diffuse_coef"]
        self._specular_coef = optimizable_tensors["specular_coef"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if not group['name'] in tensors_dict.keys():
                continue 
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc_positive, new_features_rest_positive, 
                              new_features_dc_negative, new_features_rest_negative, 
                              new_ambient_coef, new_opacities, new_scaling, new_rotation, new_diffuse_coef, new_specular_coef):
        d = {"xyz": new_xyz,
        "f_dc_positive": new_features_dc_positive,
        "f_rest_positive": new_features_rest_positive,
        "f_dc_negative": new_features_dc_negative,
        "f_rest_negative": new_features_rest_negative,
        "ambient_coef": new_ambient_coef,
        "opacity": new_opacities,
        "scaling" : new_scaling,
        "rotation" : new_rotation,
        "diffuse_coef" : new_diffuse_coef,
        "specular_coef" : new_specular_coef,
        }
        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc_positive = optimizable_tensors["f_dc_positive"]
        self._features_rest_positive = optimizable_tensors["f_rest_positive"]
        self._features_dc_negative = optimizable_tensors["f_dc_negative"]
        self._features_rest_negative = optimizable_tensors["f_rest_negative"]
        self._ambient_coef = optimizable_tensors["ambient_coef"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        self._diffuse_coef = optimizable_tensors["diffuse_coef"]
        self._specular_coef = optimizable_tensors["specular_coef"]

        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        n_init_points = self.get_xyz.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values > self.percent_dense*scene_extent)

        stds = self.get_scaling[selected_pts_mask].repeat(N,1)
        stds = torch.cat([stds, 0 * torch.ones_like(stds[:,:1])], dim=-1)
        means = torch.zeros_like(stds)
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N,1,1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)
        new_features_dc_positive = self._features_dc_positive[selected_pts_mask].repeat(N,1,1)
        new_features_rest_positive = self._features_rest_positive[selected_pts_mask].repeat(N,1,1)
        new_features_dc_negative = self._features_dc_negative[selected_pts_mask].repeat(N,1,1)
        new_features_rest_negative = self._features_rest_negative[selected_pts_mask].repeat(N,1,1)
        new_ambient_coef = self._ambient_coef[selected_pts_mask].repeat(N,1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N,1)
        new_diffuse_coef = self._diffuse_coef[selected_pts_mask].repeat(N,1)
        new_specular_coef = self._specular_coef[selected_pts_mask].repeat(N,1)

        self.densification_postfix(new_xyz, new_features_dc_positive, new_features_rest_positive,new_features_dc_negative, new_features_rest_negative, new_ambient_coef, new_opacity, new_scaling, new_rotation,
                                   new_diffuse_coef, new_specular_coef)
        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values <= self.percent_dense*scene_extent)
        
        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc_positive = self._features_dc_positive[selected_pts_mask]
        new_features_rest_positive = self._features_rest_positive[selected_pts_mask]
        new_features_dc_negative = self._features_dc_negative[selected_pts_mask]
        new_features_rest_negative = self._features_rest_negative[selected_pts_mask]
        new_ambient_coef = self._ambient_coef[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]
        new_diffuse_coef = self._diffuse_coef[selected_pts_mask]
        new_specular_coef = self._specular_coef[selected_pts_mask]

        self.densification_postfix(new_xyz, new_features_dc_positive, new_features_rest_positive,new_features_dc_negative, new_features_rest_negative, new_ambient_coef, new_opacities, new_scaling, new_rotation,
                                   new_diffuse_coef, new_specular_coef)
        
    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size):

        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0
        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)
        prune_mask = (self.get_opacity < min_opacity).squeeze()

        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        self.prune_points(prune_mask)

        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor[update_filter], dim=-1, keepdim=True)
        self.denom[update_filter] += 1

