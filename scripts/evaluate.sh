#!/bin/bash
# Evaluate a trained model on held-out test views with per-image appearance
# transfer (see evaluate_test.py).
set -e

SOURCE_PATH="/path/to/dataset/undistorted"
OUTPUT_PATH="output/scene-v1"
RESOLUTION=2

N_LIGHT=10
N_A=512
PROJECTION_DIM=64
LIGHT_FRAME=camera   # must match the setting used for training
ENCODER_POOL=avg

python evaluate_test.py -s="$SOURCE_PATH" -m="$OUTPUT_PATH" -r $RESOLUTION --with_mlp --iteration 30000 \
    --N_light $N_LIGHT --encoder_args vgg --N_a $N_A --projection_dim $PROJECTION_DIM \
    --light_frame $LIGHT_FRAME --encoder_pool $ENCODER_POOL \
    --test_config "$SOURCE_PATH/../eval_files"
