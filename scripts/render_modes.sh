#!/bin/bash
# Render per-view decompositions (ambient coefficient k_a, diffuse, specular, normals, depth,
# recreated appearance) for a trained scene (see render_modes.py).
set -e

SOURCE_PATH="/path/to/dataset/undistorted"
OUTPUT_PATH="output/scene-v1"
RESOLUTION=2

N_LIGHT=10
N_A=512
PROJECTION_DIM=64
LIGHT_FRAME=camera   # must match the setting used for training
ENCODER_POOL=avg

# Restrict rendering to the views listed in an appearance_list.txt
# (see example_test_configs/*/appearance_list.txt), or drop these two flags
# to render every view instead.
APPEARANCE_LIST="example_test_configs/lk2/appearance_list.txt"

python render_modes.py -s="$SOURCE_PATH" -m="$OUTPUT_PATH" --with_mlp -r $RESOLUTION \
    --only_from_appearance_list --appearance_list "$APPEARANCE_LIST" \
    --N_light $N_LIGHT --encoder_args vgg --N_a $N_A --projection_dim $PROJECTION_DIM \
    --light_frame $LIGHT_FRAME --encoder_pool $ENCODER_POOL
