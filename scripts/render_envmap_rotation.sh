#!/bin/bash
# Render turntable-style videos of a trained scene while rotating the
# environment light direction, with an on-screen arrow showing light
# direction (see render_rotate_envmap.py).
set -e

SOURCE_PATH="/path/to/dataset/undistorted"
OUTPUT_PATH="output/scene-v1"
RESOLUTION=2

N_LIGHT=10
N_A=512
PROJECTION_DIM=64
LIGHT_FRAME=camera   # must match the setting used for training
ENCODER_POOL=avg

python render_rotate_envmap.py -s="$SOURCE_PATH" -m="$OUTPUT_PATH" -r $RESOLUTION --with_mlp \
    --iteration 30000 \
    --viewpoints IMAGE_NAME_1.jpg IMAGE_NAME_2.jpg \
    --N_light $N_LIGHT --encoder_args vgg --N_a $N_A --projection_dim $PROJECTION_DIM \
    --light_frame $LIGHT_FRAME --encoder_pool $ENCODER_POOL
