# Resetting 3D Gaussian Splatting

FastGS reproduction code for the UNIST AI51101 project *Resetting 3D
Gaussian Splatting: When does a Learning-rate Restart Help?* by
Mir Ali Mir Seyid and Jeonghwan Lee.

The main comparison is the report's FastGS baseline versus a single
opacity and position learning-rate reset after iteration 15,000.
The reset configuration steps Adam every 24 training views after the
boundary. This is the combined-reset setting in the report's Table 2.

## Setup

Use Linux with an NVIDIA GPU, Conda, and a CUDA toolkit with `nvcc`. The
environment describes the PyTorch 1.12.1 and CUDA 11.6 configuration used
for the experiments. Set `CUDA_HOME` to your CUDA 11.x toolkit if it is
outside the compiler's default search path. For Ada GPUs with this older
PyTorch release, `TORCH_CUDA_ARCH_LIST=8.6+PTX` is the build target to try
if the extension builder rejects the GPU's native architecture.

```bash
conda env create -f environment.yml
conda activate fastgs-reset
python -m pip install --no-build-isolation \
  ./fastgs/submodules/diff-gaussian-rasterization_fastgs \
  ./fastgs/submodules/simple-knn \
  ./fastgs/submodules/fused-ssim
```

If the three extensions already import from your FastGS environment, you
can use that environment. The first LPIPS evaluation may download the
VGG and LPIPS weights into the PyTorch cache.

## Data

Set `--data-root` to a directory containing the following dataset folders.
Each scene directory needs `images/` and `sparse/0/`. The supplied
scene options use the original FastGS training/evaluation split and
image settings. Scene-specific values are in `configs/scenes.json`.

| Folder under the data root | Scenes |
|---|---|
| `mipnerf360/` | bicycle, garden, stump, room, counter, kitchen, bonsai |
| `tanksandtemples/` | train, truck |
| `db/` | drjohnson, playroom |

Get the scenes from the [Mip-NeRF 360 project](https://jonbarron.info/mipnerf360/)
and the [prepared Tanks and Temples and Deep Blending archive](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip).
The optional `--mipnerf360-root`, `--tanks-root`, and
`--deep-blending-root` flags let you point to existing dataset folders.

## Run the experiments

Activate the environment where you installed the three CUDA extensions.
Use `conda activate fastgs` if you already have a working environment
under that name. The launcher uses the Python interpreter that starts it.

The smoke command trains both variants for 64 iterations, uses a
reset boundary at 32, and checks the full training, rendering, and
metrics pipeline. Its output stays under `runs/smoke/`.

```bash
python run_experiments.py headline --smoke --scenes garden --data-root /path/to/datasets
```

Run the 30,000-iteration comparison on a single scene or across all 11.
The default seed is 1. List more seeds and GPUs to repeat the experiment.
Add `--dry-run` to print the exact commands without loading CUDA.

```bash
conda activate fastgs-reset
python run_experiments.py headline --scenes garden --data-root /path/to/datasets \
  && python summarize_results.py --runs runs
python run_experiments.py headline --seeds 1 2 3 --gpus 0 1 2 3 --data-root /path/to/datasets
```

| Suite | Cases |
|---|---|
| `headline` | Baseline and the 15k joint reset with a 24-view optimizer interval |
| `components` | Batch-only, LR-only, opacity-only, joint reset, and full Adam reset |
| `timing` | Reset at 6k, 9k, 12k, or 15k, plus the repeated-LR controls |
| `batch` | Optimizer intervals 2, 4, and 8 through 60 in increments of 4 |
| `adam` | Kept state, full reset, and 16 targeted reset or decay modes |
| `big` | FastGS-Big baseline and the seven reported optimizer intervals |

Baseline and reset variants preserve the report's normal training path:
standard or Big per-scene settings, densification through the configured
15k boundary, and final FastGS pruning at 18k, 21k, 24k, and 27k.
The position schedule reads step 1 at iteration 15,001 for the 15k
restart. In the kept-state condition, the script skips the explicit
full Adam reset. The existing opacity replacement still zeros the
opacity parameter's first and second moments.

Each run saves its arguments, logs, Gaussians, checkpoint, held-out
renders, PSNR/SSIM/LPIPS, and reset diagnostics. Rerunning skips completed
jobs. A failed training gets a new attempt. If training succeeded and
evaluation failed, rerunning evaluates the saved model. The launcher
uses at most one worker per GPU you pass in `--gpus`.

The summary produces per-run metrics and compares variants against
baselines matched by scene, model profile, seed, data path, and training
budget. It averages PSNR deltas equally across scenes. Choose the same
seed list across suites for direct comparisons. The historical report
used several batches of trials with differing counts, while the current
launcher lets you define a fresh matched seed set. The vanilla-3DGS
transfer sweep and auxiliary pilots use separate code paths.

See [third-party notices](THIRD_PARTY_NOTICES.md) for the FastGS snapshot
and bundled licenses.
