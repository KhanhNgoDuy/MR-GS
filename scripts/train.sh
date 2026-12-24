#!/bin/bash
# Train MR-GS (Phong-shaded 2D Gaussians + camera-aware Lighting Estimation Module)
# on a single COLMAP scene, with the thesis settings.
set -e

SOURCE_PATH="/path/to/dataset/undistorted"   # COLMAP scene (see README, Data layout)
OUTPUT_PATH="output/scene-v1"
RESOLUTION=2

N_LIGHT=10           # number of directional lights
N_A=512              # appearance embedding dimension
PROJECTION_DIM=64    # projection dim for the VGG-derived appearance embedding
LIGHT_FRAME=camera   # camera-aware LEM (default); "world" predicts world-frame light directions
ENCODER_POOL=avg     # global average pooling of the VGG features (default)

LAMBDA_NORMAL_PRIOR=0.1
LAMBDA_DIFFUSE=1.0
LAMBDA_LIGHT_WHITE=0.03
LAMBDA_LIGHT_SPARSITY=0.01
LAMBDA_SPECULAR_REGULARIZATION=0
LAMBDA_SKY_NORMAL=0
LAMBDA_RAY_JITTERING=0.15
LAMBDA_AMBIENT=0
ENABLE_SPECULAR_FROM=2000

# Normal priors are only loaded from disk when the normal-prior loss is active.
LOAD_NORMAL="False"
if [[ "$LAMBDA_NORMAL_PRIOR" != "0" ]]; then
    LOAD_NORMAL="True"
fi

mkdir -p "$OUTPUT_PATH"
python train.py -s="$SOURCE_PATH" -m="$OUTPUT_PATH" -r $RESOLUTION --with_mlp \
    --iteration 30000 --start_shadowed 60000 --warmup 60000 \
    --N_light $N_LIGHT --lambda_normal_prior $LAMBDA_NORMAL_PRIOR --lambda_diffuse_rgb_loss $LAMBDA_DIFFUSE \
    --lambda_light_sparsity $LAMBDA_LIGHT_SPARSITY --lambda_light_white $LAMBDA_LIGHT_WHITE \
    --lambda_specular_regularization $LAMBDA_SPECULAR_REGULARIZATION \
    --enable_specular_from $ENABLE_SPECULAR_FROM --lambda_ray_jittering $LAMBDA_RAY_JITTERING \
    --lambda_sky_normal $LAMBDA_SKY_NORMAL --lambda_ambient $LAMBDA_AMBIENT \
    --load_normal $LOAD_NORMAL \
    --encoder_args vgg --N_a $N_A --projection_dim $PROJECTION_DIM \
    --light_frame $LIGHT_FRAME --encoder_pool $ENCODER_POOL
