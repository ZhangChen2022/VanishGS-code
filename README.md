<div align="center">

# VanishGS

**Dual-Path Modeling of Primitive Disappearance for Pruning 3D Gaussian Splatting**

**ICLR 2027**

Zhang Chen · Mengting Yu · Shuai Wan · Fuzheng Yang · Junhui Hou

[Project page](https://zhangchen2022.github.io/VanishGS/) · [Paper](https://zhangchen2022.github.io/VanishGS/assets/VanishGS.pdf) · [Interactive comparisons](https://zhangchen2022.github.io/VanishGS/#demo) · [Method animation](https://zhangchen2022.github.io/VanishGS/#method) · [BibTeX](VanishGS.bib)

</div>

**Which Gaussians can we remove with the smallest change to the rendered image?**
VanishGS estimates the cost of removing each Gaussian from a trained 3DGS scene. It scores two ways a primitive can disappear. Its opacity can fall to zero, or its spatial extent can collapse. The sum of these two distortion estimates determines which Gaussians survive.

[![VanishGS renders the scene, estimates opacity and scale distortion, then keeps the highest-scoring Gaussians.](assets/overview.jpg)](https://zhangchen2022.github.io/VanishGS/#method)

This is the official **zero-shot pruning** implementation. [VanishGS.py](VanishGS.py) takes a trained PLY and camera poses and writes a smaller PLY in the same format. Scoring uses differentiable rendering and requires no ground-truth images or optimization steps.

On Mip-NeRF 360 at **90% pruning**, the paper reports **21.329 dB** mean PSNR immediately after pruning and **26.808 dB** after 5,000 fine-tuning steps. The commands below run the zero-shot experiment. The separate fine-tuning procedure is outside this release. [See Tables 2 and 3](https://zhangchen2022.github.io/VanishGS/assets/VanishGS.pdf#page=8).

## Installation

Use an NVIDIA GPU, a CUDA toolkit with `nvcc`, and a compatible C++ compiler. The three CUDA extensions follow the [official 3DGS implementation](https://github.com/graphdeco-inria/gaussian-splatting/tree/54c035f7834b564019656c3e3fcc3646292f727d). Run the following commands in a Bash shell.

```bash
git clone --recursive https://github.com/ZhangChen2022/VanishGS-code.git
cd VanishGS-code
conda env create -f environment.yml
conda activate gaussian_splatting
python VanishGS.py --help
```

If you cloned without `--recursive`, run `git submodule update --init --recursive` before creating the environment. This also fetches GLM for the rasterizer. A GitHub source ZIP omits the submodule contents.

The supplied [environment.yml](environment.yml) uses the upstream Python 3.7.13, PyTorch 1.12.1 and CUDA 11.6 environment. If you already have a compatible 3DGS environment, activate it and check that `python VanishGS.py --help` works. If the rasterizer rejects `antialiasing`, rebuild the pinned extensions from the repository root.

```bash
python -m pip install --no-build-isolation ./submodules/diff-gaussian-rasterization ./submodules/simple-knn ./submodules/fused-ssim
```

## Prune a trained scene

Start with a **degree-3 spherical harmonics** 3DGS model and the **training cameras** for that scene. An ordinary XYZ or RGB point cloud lacks the Gaussian parameters. Each camera entry in the 3DGS JSON array provides `width`, `height`, `fx`, `fy`, `position` and `rotation`.

Set these paths to your own files. Use a fresh output directory to preserve the original model.

```bash
MODEL=/path/to/trained/bicycle
VIEWS="$MODEL/cameras_train.json"
RUN=output/bicycle-prune90
ITER=30000
```

**Check the camera split.** VanishGS scores every entry in the file. If your `cameras.json` already contains training views only, set `VIEWS="$MODEL/cameras.json"` and skip the next block.

<details>
<summary>Prepare training views from a standard 3DGS COLMAP run with --eval</summary>

The included [COLMAP loader](scene/dataset_readers.py) holds out every eighth image in sorted filename order, starting at index 0. [Scene](scene/__init__.py) exports both splits to `cameras.json`. For the default split without `--train_test_exp`, the following snippet writes a separate training-only file and preserves the original. For a custom split, use your actual training list instead.

```bash
python - "$MODEL/cameras.json" "$MODEL/cameras_train.json" <<'PY'
import json, sys
from pathlib import Path

views = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
names = sorted(v["img_name"] for v in views)
assert len(names) == len(set(names)), "Expected one entry per image"
held_out = set(names[::8])
train = [v for v in views if v["img_name"] not in held_out]
assert train, "Empty training split"
Path(sys.argv[2]).write_text(json.dumps(train, indent=2), encoding="utf-8")
print(f"{len(train)} training views, {len(held_out)} held out")
PY
```

</details>

### Remove 90% of the Gaussians

```bash
python VanishGS.py \
  --start_pointcloud "$MODEL/point_cloud/iteration_${ITER}/point_cloud.ply" \
  --json_path "$VIEWS" \
  --output_path "$RUN/point_cloud/iteration_${ITER}" \
  --prune_ratio 0.90 --num_probes 1 --seed 0 \
  --save_scores --timing_json "$RUN/timing.json"
```

The paper uses all training views with one independent Rademacher projection per view. Each projection estimates diagonal Gauss–Newton terms through a backward pass. The script ranks the combined opacity and scale scores and retains approximately **10%** of the input Gaussians in this example.

| Option | Default | Meaning |
| --- | --- | --- |
| `--prune_ratio` | `0.7` | Fraction to **remove**, strictly between 0 and 1 |
| `--num_probes` | `1` | Random projections per view, at least one |
| `--seed` | `0` | Seed for the random probes |
| `--eps` | `1e-4` | Stabilizer for the opacity term |
| `--white_background` | off | Use a white background if the model was trained with one |
| `--invert_axes` | off | Flip the camera-to-world Y and Z axes for poses that require it |

### Inspect the output

```text
output/bicycle-prune90/
├── point_cloud/iteration_30000/
│   ├── point_cloud.ply
│   └── vanishgs_hutchinson_scores.npz
└── timing.json
```

The PLY contains the surviving Gaussians. With `--save_scores`, the NPZ stores `H_opacity`, `H_scale`, `D_opacity`, `D_scale`, `D_total` and the Boolean `alive_mask` in the original point order. Omit that flag to save disk space. The optional `--timing_json` records elapsed times, view count and input/output Gaussian counts.

## Render and evaluate

For held-out evaluation, supply the original scene images and COLMAP data. The bundled renderer reads `cfg_args` from the model directory. Copy it from your own compatible 3DGS training run and keep the original image folder, resolution and background settings. Only use a trusted configuration because the upstream loader evaluates its contents as Python.

```bash
SCENE=/path/to/mipnerf360/bicycle
cp "$MODEL/cfg_args" "$RUN/cfg_args"
python render.py -s "$SCENE" -m "$RUN" --iteration "$ITER" --eval --skip_train
python metrics.py -m "$RUN"
```

Rendered views and reference images appear under `$RUN/test/ours_30000/` for the example above. Check `$RUN/results.json` for mean PSNR, SSIM and LPIPS, and `$RUN/per_view.json` for individual views. The first LPIPS evaluation may download pretrained weights.

## Citation

If you use VanishGS in your research, please cite our ICLR 2027 paper. [Download BibTeX](VanishGS.bib) · [Citation metadata](CITATION.cff)

```bibtex
@inproceedings{chen2027vanishgs,
  title     = {{VanishGS}: Dual-Path Modeling of Primitive Disappearance for Pruning {3D Gaussian Splatting}},
  author    = {Chen, Zhang and Yu, Mengting and Wan, Shuai and Yang, Fuzheng and Hou, Junhui},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## Acknowledgments and license

We thank Kerbl et al. for [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and the maintainers of [diff-gaussian-rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization), [simple-knn](https://gitlab.inria.fr/bkerbl/simple-knn) and [fused-ssim](https://github.com/rahul-goel/fused-ssim). The bundled 3DGS code is subject to its [original license](LICENSE.md). Each submodule retains its own license.
