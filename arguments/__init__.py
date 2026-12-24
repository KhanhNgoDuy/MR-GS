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

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None 
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 2 # degree for SH_gauss and SH_env
        self._source_path = ""
        self.eval_file = ""
        self._model_path = "output"
        self._images = "images"
        self._resolution = 2
        self._white_background = False
        self.data_device = "cuda"
        self.eval = True
        self.with_mlp = False
        self.mlp_W = 64
        self.mlp_D = 3
        self.N_a = 24
        self.N_light = 1
        self.light_frame = "camera"    # camera (default): LEM predicts camera-frame light dirs, rotated to world with the camera pose; world: predicts world-frame dirs directly
        self.vgg_layer = "relu5_1"     # VGG layer feeding the LEM (relu4_1 / relu5_1: 512 channels; relu3_1: 256, needs --N_a 256)
        self.spatial_no_thumb = False  # spatial LEM: drop the 16x16 RGB thumbnail input (default: VGG map + thumbnail)
        self.spatial_grid = 4          # spatial LEM: pooled layout grid size
        self.encoder_sky_mask = False  # True: sky pixels (sky_masks) are set to black in the LEM input, like the Blender renders
        self.encoder_pool = "avg"      # avg: global-average-pooled VGG feature (original); spatial: conv head on the VGG feature map + image thumbnail
        self.ambient_mode = "relu"   # SH ambient (degree>0) only: relu = original (clip negative light); pos1 = degree 1, non-negative by construction (a + b.n with |b| < a per channel); irr = irradiance band weights 1, 2/3, 1/4 (use with lambda_ambient_neg)
        self.ambient_sh_degree = 0   # 0 = single RGB ambient light (original MR-GS); L>0 = SH ambient of degree L
        self.projection_dim = 0
        self.weight_paths = ""
        self.encoder_args = ""

        self.load_normal = "A string, either True or False (use eval func)"
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.depth_ratio = 0.0
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 40_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.feature_lr = 0.002 # for SH_gauss
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.opacity_cull = 0.05 
        self.lambda_dist = 100 
        self.lambda_normal = 0.05 

        self.start_shadowed = 20500 
        self.warmup = 20000

        self.start_regularization = 6000
        self.densification_interval = 500
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold = 0.0002

        self.env_lr = 0.02
        self.mlp_lr = 0.002
        self.mlp_lr_final_ratio = 10.0
        self.embedding_lr = 0.002
        self.embedding_lr_final_ratio = 10
        self.ambient_coef_lr= 0.0025

        self.gauss_loss_lambda = 0.001
        self.env_loss_lambda = 0.05
        self.consistency_loss_lambda_init = 1.0
        self.consistency_loss_lambda_final_ratio = 1.0 
        self.shadow_loss_lambda=10.0
        
        # Ambient/diffuse/specular decomposition losses
        self.diffuse_lr = 0.002
        self.specular_lr = 0.002
        self.lambda_diffuse_rgb_loss = 1.
        self.lambda_ambient_coef_regularization = 0.
        self.lambda_ambient_smooth = 0.
        self.lambda_diffuse_smooth = 0.
        self.lambda_specular_smooth = 0.
        self.lambda_normal_smooth = 0.
        self.lambda_normal_prior = 0.
        self.lambda_light_sparsity = 0.
        self.lambda_direction = 0.
        self.lambda_light_white = 0.
        self.lambda_specular_regularization = 0.
        self.lambda_ambient_light = 0.
        self.lambda_ambient = 0.
        self.lambda_sky_normal = 0.
        self.lambda_sky_mean = 0.
        
        self.enable_specular_from = 0
        self.lambda_ray_jittering = 0.
        self.lambda_ambient_neg = 0.   # SH ambient: penalty on negative ambient light anywhere on the sphere
        self.loss_sky_mask = False         # True: sky pixels (sky_masks) are excluded from the photometric/geometry losses
        self.sky_mask_prob = 0.            # prob. that the LEM input is sky-masked in a training step (test time: full image)
        self.lambda_sky_consistency = 0.   # light-direction consistency between LEM(full image) and LEM(sky-masked image)
        self.lem_aug_flip = 0.             # prob. of horizontally flipping the LEM input (camera frame only); predicted lights are flipped back
        self.lem_aug_rot = 0.              # max in-plane rotation (deg) of the LEM input (camera frame only); predicted lights are rotated back
 
        super().__init__(parser, "Optimization Parameters")

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
