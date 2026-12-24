#!/bin/bash
# Swap lighting between two independently trained scenes (A<->B) and render
# the cycle-consistency result (see cross_light_cycle.py).
set -e

MODEL_A="output/scene-a-v1"
MODEL_B="output/scene-b-v1"
DATA_A="/path/to/dataset_a/undistorted"
DATA_B="/path/to/dataset_b/undistorted"
IMAGE_A="IMAGE_NAME_A.jpg"
IMAGE_B="IMAGE_NAME_B.jpg"
RESOLUTION=4

N_LIGHT=10
N_A=512
PROJECTION_DIM=64
LIGHT_FRAME=camera   # must match the setting used for training
ENCODER_POOL=avg

python cross_light_cycle.py \
    --model_path_A "$MODEL_A" --model_path_B "$MODEL_B" \
    --source_path_A "$DATA_A" --source_path_B "$DATA_B" \
    --image_name_A "$IMAGE_A" --image_name_B "$IMAGE_B" \
    --with_mlp -r $RESOLUTION --model_path "$MODEL_A" \
    --N_light $N_LIGHT --encoder_args vgg --N_a $N_A --projection_dim $PROJECTION_DIM \
    --light_frame $LIGHT_FRAME --encoder_pool $ENCODER_POOL \
    --load_normal False
