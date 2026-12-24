#!/bin/bash
# Relight scene A's camera A using the lighting extracted from each image in
# folder B (see cross_light_image.py).
set -e

MODEL_A="output/scene-a-v1"
DATA_A="/path/to/dataset_a/undistorted"
CAMERA_A="IMAGE_NAME.jpg"          # image in scene A providing camera + base lighting
FOLDER_B="/path/to/reference_photos" # folder of photos to take the target lighting from
RESOLUTION=2

N_LIGHT=10
N_A=512
PROJECTION_DIM=64
LIGHT_FRAME=camera   # must match the setting used for training
ENCODER_POOL=avg

python cross_light_image.py \
    --model_path "$MODEL_A" --source_path_A "$DATA_A" --camera_A "$CAMERA_A" --folder_B "$FOLDER_B" \
    --with_mlp -r $RESOLUTION \
    --N_light $N_LIGHT --encoder_args vgg --N_a $N_A --projection_dim $PROJECTION_DIM \
    --light_frame $LIGHT_FRAME --encoder_pool $ENCODER_POOL \
    --load_normal False
