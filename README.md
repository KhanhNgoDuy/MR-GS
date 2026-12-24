# MR-GS: Multi-Light Relightable Gaussian Splatting with Phong Reflectance from In-the-Wild Images

## ICIP 2026 · [Project page](https://khanhngoduy.github.io/MR-GS/)

MR-GS reconstructs an outdoor scene from in-the-wild photo collections (photos taken
at different times of day and under different weather) and makes it relightable.

- **Phong-shaded 2D Gaussians.** Each Gaussian stores an ambient coefficient `k_a`,
  a diffuse coefficient `k_d` and a specular coefficient `k_s`, and is shaded with
  the Phong reflection model.
- **Multi-light illumination.** The lighting of each photo is approximated by
  `N = 10` directional lights (direction, color, intensity) plus one RGB ambient light.
- **Lighting Estimation Module (LEM).** A VGG encoder followed by an MLP predicts
  the lighting of each photo from the photo itself, so a trained scene can be
  relit with the lighting of any other photo, even one from a different scene.
- **Camera-aware light directions.** The LEM predicts light directions relative to
  the camera that took the photo and rotates them into the scene with the camera pose.
- **Physics-aware regularization** (normal prior, light sparsity, white-light prior,
  ray jittering) keeps the decomposition into material and lighting plausible.

## Default setting

The default configuration is the one used in the thesis and paper:

| Option | Default | Meaning |
| --- | --- | --- |
| `--light_frame` | `camera` | The LEM predicts camera-relative light directions, rotated to world coordinates with the camera pose. `world` predicts world directions directly. |
| `--encoder_pool` | `avg` | Global average pooling of the VGG features before the MLP. |
| `--N_light` | `10` (set in the scripts) | Number of directional lights. |
| `--ambient_sh_degree` | `0` | One constant RGB ambient light. |

Command-line values always take precedence over the `cfg_args` saved with a
trained model. When you evaluate or render a model, pass the same `--light_frame`
and `--encoder_pool` that were used for training. The scripts in
[scripts/](scripts) do this through their `LIGHT_FRAME` and `ENCODER_POOL` variables.

### Experimental options

These were used for analyses in the thesis and are off by default:

- `--ambient_sh_degree 1|2` with `--ambient_mode pos1|irr`: an ambient light that
  varies with the surface orientation (spherical harmonics). In our experiments it
  absorbed part of the sunlight and did not improve the results.
- `--encoder_pool spatial`: a convolutional head on the VGG feature map instead of
  average pooling.

## Setup

### Environment

```bash
conda env create --file environment.yml
conda activate mrgs
```

Alternatively, with an existing Python 3.9 + CUDA 12.1 + PyTorch 2.1 environment:

```bash
pip install -r requirements.txt
```

### Submodules

The rasterizer and KNN ops are expected under `submodules/`:

```bash
git clone https://github.com/hbb1/diff-surfel-rasterization submodules/diff-surfel-rasterization
git clone https://gitlab.inria.fr/bkerbl/simple-knn.git submodules/simple-knn
pip install submodules/diff-surfel-rasterization submodules/simple-knn
```

### Pretrained VGG weights

The LEM uses a pretrained VGG encoder (the weights released with
[pytorch-AdaIN](https://github.com/naoto0804/pytorch-AdaIN)). Download them into
`pretrained_weights/`:

```bash
wget -P pretrained_weights https://github.com/naoto0804/pytorch-AdaIN/releases/download/v0.0.0/vgg_normalised.pth
```


## Data

We use three scenes of [NeRF-OSR](https://github.com/r00tman/NeRF-OSR):
Landwehrplatz (`lwp`), Ludwigskirche (`lk2`) and Staatstheater (`st`).

### Final layout

Every path the code needs is derived from the scene folder, so nothing has to be
edited in the code. Each scene must look like this:

```
<data_root>/<scene>/                 # e.g. data/lk2
├── undistorted/                     # pass this folder as -s / SOURCE_PATH
│   ├── images/                      # undistorted photos (COLMAP image_undistorter)
│   ├── sparse/0/                    # COLMAP cameras.bin, images.bin, points3D.bin
│   ├── masks/                       # one mask per photo, same file stem (.png), white = keep
│   ├── normals/                     # Marigold normal maps, same file name as the photo
│   ├── sky_masks/                   # sky masks, same file name as the photo
│   └── <scene>_split.csv            # train/test split (any file ending in split.csv)
└── eval_files/                      # only needed for evaluation
    ├── test_config.py
    └── eval_mask/                   # NeRF-OSR evaluation masks, one per test photo
```

### Step by step

Obtain the photos, masks and COLMAP reconstructions of the scenes from the
[NeRF-OSR](https://github.com/r00tman/NeRF-OSR) dataset; please refer to its
authors for download and preprocessing instructions. The code expects undistorted
images with a `PINHOLE` or `SIMPLE_PINHOLE` camera model. Then:

1. **Generate the normal priors and sky masks** (used by the normal loss):

   ```bash
   pip install diffusers transformers accelerate
   python tools/prepare_normals.py   --source_path <data_root>/<scene>/undistorted
   python tools/prepare_sky_masks.py --source_path <data_root>/<scene>/undistorted
   ```

   Both scripts skip files that already exist, so they can be resumed.

2. **Add the split and the evaluation files** provided in this repository:

   ```bash
   cp example_test_configs/<scene>/<scene>_split.csv <data_root>/<scene>/undistorted/
   mkdir -p <data_root>/<scene>/eval_files
   cp example_test_configs/<scene>/test_config.py   <data_root>/<scene>/eval_files/
   ```

   Then put the evaluation masks into `<data_root>/<scene>/eval_files/eval_mask/`.
   `test_config.py` finds them relative to its own location.

3. **Set the paths in the scripts.** In each script in [scripts/](scripts), set
   `SOURCE_PATH=<data_root>/<scene>/undistorted` and choose an `OUTPUT_PATH`.
   `scripts/evaluate.sh` reads the test configuration from `$SOURCE_PATH/../eval_files`.

## Usage

Edit the paths at the top of each script before running it:

| Script | Purpose |
| --- | --- |
| `scripts/train.sh` | Train a scene with the thesis settings |
| `scripts/evaluate.sh` | Evaluate on the held-out test views (PSNR / SSIM / MSE / MAE) |
| `scripts/render_modes.sh` | Render the decomposition: ambient coefficient, diffuse, specular, normals, depth |
| `scripts/render_envmap_rotation.sh` | Render a video while rotating the light around the scene |
| `scripts/cross_light_transfer.sh` | Relight a scene with the lighting of each photo in a folder (any outdoor photos) |
| `scripts/cross_light_cycle.sh` | Swap the lighting between two trained scenes |

Each script calls the Python entry point with the same purpose (`train.py`,
`evaluate_test.py`, `render_modes.py`, `render_rotate_envmap.py`,
`cross_light_image.py`, `cross_light_cycle.py`). Run any of them with `--help`
for the full list of options.

`compute_metrics.py` averages `quantitative.json` over several runs of the same
experiment (e.g. `-v1`, `-v2`, `-v3` seeds):

```bash
python compute_metrics.py <experiment-name> --base_dir "output*"
```

When the lighting of an external photo is transferred to a scene
(`cross_light_*`), the photo has no camera pose. Its camera-relative light
directions are placed relative to the camera that renders the scene.

## Citation

```bibtex
@inproceedings{ngo2026mrgs,
  author    = {Ngo, Duy-Khanh and Do, Huu-Phu and Huang, Ching-Chun},
  title     = {Multi-Light Relightable Gaussian Splatting with Phong Reflectance from In-the-Wild Images},
  booktitle = {IEEE International Conference on Image Processing (ICIP)},
  year      = {2026},
}
```

## Acknowledgments

This code builds on
[3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/),
[2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) and
[LumiGauss](https://arxiv.org/abs/2408.04474). Please also cite them:

```bibtex
@Article{kerbl3Dgaussians,
  author  = {Kerbl, Bernhard and Kopanas, Georgios and Leimk{\"u}hler, Thomas and Drettakis, George},
  title   = {3D Gaussian Splatting for Real-Time Radiance Field Rendering},
  journal = {ACM Transactions on Graphics},
  number  = {4}, volume = {42}, year = {2023}
}

@inproceedings{huang2024gs2d,
  title     = {2D Gaussian Splatting for Geometrically Accurate Radiance Fields},
  author    = {Huang, Binbin and Yu, Zehao and Chen, Anpei and Geiger, Andreas and Gao, Shenghua},
  booktitle = {ACM SIGGRAPH 2024 Conference Papers},
  year      = {2024}
}

@InProceedings{kaleta2025lumigauss,
  title     = {LumiGauss: Relightable Gaussian Splatting in the Wild},
  author    = {Kaleta, Joanna and Kania, Kacper and Trzcinski, Tomasz and Kowalski, Marek},
  booktitle = {WACV},
  year      = {2025}
}
```

## License

Released for non-commercial research and evaluation use under the Gaussian-Splatting
license inherited from 3D Gaussian Splatting; see [LICENSE.md](LICENSE.md).
