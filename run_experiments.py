"""Run the FastGS learning-rate restart experiments."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FASTGS = ROOT / "fastgs"
SCENES = json.loads((ROOT / "configs/scenes.json").read_text())
METRICS = ("PSNR", "SSIM", "LPIPS")
PARTIAL_ADAM = (
    "xyz", "f_dc", "f_rest", "opacity", "scaling", "rotation", "step_only",
    "exp_avg_only", "exp_avg_sq_only", "xyz_exp_avg", "xyz_exp_avg_sq",
    "xyz_exp_avg_exp_avg_sq", "xyz_scaling_exp_avg", "xyz_scaling_exp_avg_exp_avg_sq",
)


@dataclass(frozen=True)
class Variant:
    name: str
    profile: str = "fastgs"
    reset_at: int = 15000
    interval: int = 0
    restart_lr: bool = False
    reset_opacity: bool = False
    adam: str = "keep"
    repeated: tuple = ()

    def flags(self, boundary):
        flags = [
            "--reset_iteration", str(boundary),
            "--optimizer_step_after_reset_interval", str(self.interval),
            "--learning_rate_reset" if self.restart_lr else "--no-learning_rate_reset",
            "--no-optimizer_step_reset",
        ]
        if self.reset_opacity:
            flags += ["--opacity_reset_at_reset_iteration", "--opacity_reset_value", "0.1"]
        if self.repeated:
            flags += ["--learning_rate_reset_on_opacity_reset"]
            if self.repeated != ("all",):
                flags += ["--learning_rate_reset_on_opacity_reset_iterations", *map(str, self.repeated)]
        if self.adam == "all":
            flags += ["--adam_state_reset_at_reset_iteration"]
        elif self.adam != "keep":
            flags += ["--adam_partial_reset_mode", self.adam]
        return flags


def joint(interval=24, reset_at=15000, profile="fastgs", adam="keep"):
    name = "joint_r{}_b{}".format(reset_at, interval)
    if adam != "keep":
        name += "_" + adam
    return Variant(name, profile, reset_at, interval, True, True, adam)


BASE = Variant("baseline")
BIG_BASE = Variant("baseline", profile="fastgs-big")
SUITES = {
    "headline": [BASE, joint()],
    "components": [
        BASE, Variant("batch_only_b40", interval=40), Variant("lr_only", restart_lr=True),
        Variant("opacity_only_b16", interval=16, reset_opacity=True), joint(), joint(adam="all"),
    ],
    "timing": [BASE, *(joint(interval, boundary) for boundary, interval in
                       ((6000, 12), (6000, 40), (9000, 24), (12000, 24), (12000, 40), (15000, 24))),
               Variant("repeat_all_lr", repeated=("all",)),
               Variant("repeat_all_lr_and_15k", restart_lr=True, repeated=("all",)),
               Variant("repeat_3k_9k_lr", repeated=(3000, 9000))],
    "batch": [BASE, *(joint(interval) for interval in (2, 4, *range(8, 61, 4)))],
    "adam": [BASE, joint(), joint(adam="all"),
             *(joint(adam="adam_reset_" + name) for name in PARTIAL_ADAM),
             joint(adam="adam_decay_xyz_0p1"), joint(adam="adam_decay_xyz_scaling_0p1")],
    "big": [BIG_BASE, *(joint(interval, profile="fastgs-big") for interval in (1, 2, 4, 8, 16, 24, 32))],
}


@dataclass(frozen=True)
class Job:
    variant: Variant
    scene: str
    source: Path
    seed: int
    output: Path
    smoke: bool

    @property
    def iterations(self):
        return 64 if self.smoke else 30000

    def commands(self, destination):
        py = [sys.executable, "-u"]
        options = SCENES[self.scene][self.variant.profile]
        boundary = 32 if self.smoke else self.variant.reset_at
        train = [
            *py, "train.py", "-s", str(self.source), "-m", str(destination),
            "--eval", "--optimizer_type", "default", "--seed", str(self.seed),
            "--iteration", str(self.seed), "--iterations", str(self.iterations),
            "--save_iterations", str(self.iterations), "--checkpoint_iterations", str(self.iterations),
            "--test_iterations", "999999", "--data_device", "cuda", "--diagnostics_logging",
            "--densification_interval", "100" if self.variant.profile == "fastgs-big" else "500",
            "--densify_until_iter", "32" if self.smoke else "15000",
            *options["train"], *self.variant.flags(boundary), "--final_prune_iterations",
        ]
        train += ["-r", "8"] if self.smoke else ["18000", "21000", "24000", "27000"]
        render = [*py, "render.py", "-m", str(destination), "--iteration", str(self.iterations),
                  "--skip_train", *options["render"]]
        metrics = [*py, "metrics.py", "-m", str(destination)]
        return train, render, metrics

    def metadata(self):
        return dict(profile=self.variant.profile, variant=self.variant.name, scene=self.scene,
                    source=str(self.source), seed=self.seed, iterations=self.iterations,
                    train_arguments=self.commands(Path("<attempt>"))[0][3:])


def plan(args):
    scenes = args.scenes or (["garden"] if args.smoke else list(SCENES))
    root = args.output.resolve()
    if args.smoke:
        root /= "smoke"
    sources = {"mipnerf360": args.mipnerf360_root, "tanksandtemples": args.tanks_root,
               "db": args.deep_blending_root}
    return [
        Job(variant, scene, ((sources[SCENES[scene]["family"]] or
                              args.data_root / SCENES[scene]["family"]) / scene).resolve(), seed,
            root / variant.profile / variant.name / scene / "seed_{:03d}".format(seed), args.smoke)
        for scene in scenes for seed in args.seeds for variant in SUITES[args.suite]
    ]


def read_metrics(path, iterations):
    try:
        values = json.loads(path.read_text())["ours_{}".format(iterations)]
        return {key: float(values[key]) for key in METRICS if math.isfinite(float(values[key]))}
    except (OSError, ValueError, TypeError, KeyError):
        return {}


def run_attempt(job, gpu):
    metadata = job.metadata()
    job.output.mkdir(parents=True, exist_ok=True)
    record = job.output / "job.json"
    if record.exists() and json.loads(record.read_text()) != metadata:
        raise ValueError("Existing run has different settings. Select a new --output.")
    record.write_text(json.dumps(metadata, indent=2) + "\n")
    attempts = sorted(job.output.glob("attempt_[0-9]*"))
    for previous in reversed(attempts):
        if (previous / "complete").is_file() and len(read_metrics(previous / "results.json", job.iterations)) == len(METRICS):
            return "Reused " + str(previous.relative_to(job.output))
    attempt = attempts[-1] if attempts else None
    if attempt is None or not (attempt / "trained").is_file():
        attempt = job.output / "attempt_{:04d}".format(len(attempts) + 1)
        attempt.mkdir()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), WANDB_MODE="disabled",
               PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", MPLCONFIGDIR=str(attempt / ".matplotlib"))
    train, render, metrics = job.commands(attempt)

    def execute(name, command):
        with (attempt / (name + ".log")).open("a") as log:
            log.write("\n" + " ".join(shlex.quote(value) for value in command) + "\n")
            log.flush()
            subprocess.run(command, check=True, cwd=FASTGS, env=env, stdout=log, stderr=subprocess.STDOUT)

    trained = attempt / "trained"
    if not trained.is_file():
        execute("train", train)
        ply = attempt / "point_cloud" / "iteration_{}".format(job.iterations) / "point_cloud.ply"
        checkpoint = attempt / "chkpnt{}.pth".format(job.iterations)
        if not (ply.is_file() and checkpoint.is_file()):
            raise RuntimeError("Training did not write both the saved Gaussians and checkpoint")
        trained.touch()
    execute("render", render)
    results = attempt / "results.json"
    if results.exists():
        results.unlink()
    execute("metrics", metrics)
    if len(read_metrics(results, job.iterations)) != len(METRICS):
        raise RuntimeError("Evaluation did not produce finite PSNR, SSIM and LPIPS")
    (attempt / "complete").touch()
    return str(attempt.relative_to(job.output))


def launch(args, jobs):
    missing = sorted({str(job.source) for job in jobs if
                      not (job.source / "sparse/0").is_dir() or not (job.source / "images").is_dir()})
    if missing:
        raise ValueError("Expected images/ and sparse/0/ in these COLMAP scene directories:\n" + "\n".join(missing))
    probe = (
        "import torch, fused_ssim, simple_knn._C, diff_gaussian_rasterization_fastgs; "
        "assert torch.cuda.is_available(), 'CUDA is unavailable'; torch.empty(1, device='cuda')"
    )
    for gpu in args.gpus:
        result = subprocess.run(
            [sys.executable, "-c", probe], cwd=FASTGS, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONDONTWRITEBYTECODE="1"),
        )
        if result.returncode:
            detail = result.stderr.strip().splitlines()
            error = detail[-1] if detail else "Probe exited with code {}".format(result.returncode)
            raise RuntimeError(
                "FastGS preflight failed on GPU {} using {}. {}\n"
                "Activate the Conda environment with the FastGS CUDA extensions installed "
                "(for example, conda activate fastgs-reset), then retry. See README.md for setup."
                .format(gpu, sys.executable, error)
            )
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def worker(device, group):
            failures = 0
            for job in group:
                print("GPU {}  {}  {}  seed {}".format(device, job.variant.name, job.scene, job.seed), flush=True)
                try:
                    outcome = run_attempt(job, device)
                    print("Finished {}  {}".format(job.output, outcome), flush=True)
                except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
                    failures += 1
                    print("Failed {}. {}. See attempt logs.".format(job.output, exc), file=sys.stderr, flush=True)
            return failures

        with ThreadPoolExecutor(max_workers=len(args.gpus)) as executor:
            pending = [executor.submit(worker, gpu, jobs[index::len(args.gpus)])
                       for index, gpu in enumerate(args.gpus)]
            failures = sum(future.result() for future in pending)
    return int(failures > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--mipnerf360-root", type=Path)
    parser.add_argument("--tanks-root", type=Path)
    parser.add_argument("--deep-blending-root", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--scenes", nargs="+", choices=SCENES)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--gpus", nargs="+", type=int, default=[0])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="64 iterations and a boundary at 32")
    args = parser.parse_args()
    for name, values in (("GPUs", args.gpus), ("seeds", args.seeds), ("scenes", args.scenes or [])):
        if len(values) != len(set(values)):
            parser.error("{} must be unique".format(name))
    if min(args.gpus + args.seeds) < 0:
        parser.error("GPU indices and seeds must be nonnegative")
    if args.smoke and args.suite != "headline":
        parser.error("--smoke is supported for headline")
    jobs = plan(args)
    print("Suite {} with {} jobs".format(args.suite, len(jobs)), flush=True)
    if args.dry_run:
        for job in jobs:
            for command in job.commands(job.output / "attempt_0001"):
                print(" ".join(shlex.quote(value) for value in command))
        return 0
    try:
        return launch(args, jobs)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, "{}\n".format(exc))


if __name__ == "__main__":
    raise SystemExit(main())
