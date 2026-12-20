#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import numpy as np
import os, random, time, json, csv
from random import randint
from lpipsPyTorch import lpips
from utils.loss_utils import l1_loss
from fused_ssim import fused_ssim as fast_ssim
from gaussian_renderer import render_fastgs, network_gui_ws
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
import wandb
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
import matplotlib.pyplot as plt
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

from utils.fast_utils import compute_gaussian_score_fastgs, sampling_cameras
def print_stats(name, tensor):
                print(f"\n{name}")
                print(f"  Mean : {tensor.mean().item():.6f}")
                print(f"  Std  : {tensor.std().item():.6f}")
                print(f"  Min  : {tensor.min().item():.6f}")
                print(f"  Max  : {tensor.max().item():.6f}")

DEFAULT_RESET_ITERATION = 15_000
PARAMETER_DTYPE_ALIASES = {
    "float32": "float32",
    "fp32": "float32",
    "float": "float32",
    "float16": "float16",
    "fp16": "float16",
    "half": "float16",
}
FEATURES_REST_DTYPE_ALIASES = PARAMETER_DTYPE_ALIASES
PARAMETER_DTYPE_ARGS = [
    "xyz_dtype",
    "features_dc_dtype",
    "features_rest_dtype",
    "opacity_dtype",
    "scaling_dtype",
    "rotation_dtype",
]
MAIN_PARAMETER_DTYPE_ARGS = [
    "xyz_dtype",
    "features_dc_dtype",
    "opacity_dtype",
    "scaling_dtype",
    "rotation_dtype",
]
ADAM_PARTIAL_RESET_MODES = [
    "none",
    "adam_reset_xyz",
    "adam_reset_f_dc",
    "adam_reset_f_rest",
    "adam_reset_opacity",
    "adam_reset_scaling",
    "adam_reset_rotation",
    "adam_reset_step_only",
    "adam_reset_exp_avg_only",
    "adam_reset_exp_avg_sq_only",
    "adam_reset_xyz_exp_avg",
    "adam_reset_xyz_exp_avg_sq",
    "adam_reset_xyz_exp_avg_exp_avg_sq",
    "adam_reset_xyz_scaling_exp_avg",
    "adam_reset_xyz_scaling_exp_avg_exp_avg_sq",
    "adam_decay_xyz_0p1",
    "adam_decay_xyz_scaling_0p1",
]

def infer_reset_mode(learning_rate_reset, optimizer_step_reset):
    if learning_rate_reset and optimizer_step_reset:
        return "both"
    if learning_rate_reset:
        return "lr_only"
    if optimizer_step_reset:
        return "opt_only"
    return "none"

def effective_schedule_iteration(iteration, reset_enabled, reset_base=None, reset_iteration=DEFAULT_RESET_ITERATION):
    active_reset_base = None
    if iteration > reset_iteration and reset_enabled:
        active_reset_base = reset_iteration
    if reset_base is not None and iteration > reset_base:
        active_reset_base = max(active_reset_base or reset_base, reset_base)
    if active_reset_base is not None:
        return iteration - active_reset_base
    return iteration

def default_optimizer_step_due(iteration):
    if iteration <= 15_000:
        return True
    if iteration <= 20_000:
        return iteration % 32 == 0
    return iteration % 64 == 0

def custom_optimizer_step_due(iteration, interval, reset_iteration=DEFAULT_RESET_ITERATION):
    if interval <= 0:
        return default_optimizer_step_due(iteration)
    if iteration <= reset_iteration:
        return True
    return (iteration - reset_iteration) % interval == 0

def checkpoint_path(model_path, iteration):
    return os.path.join(model_path, f"chkpnt{iteration}.pth")

def save_training_checkpoint(gaussians, opt, model_path, iteration):
    path = checkpoint_path(model_path, iteration)
    torch.save((gaussians.capture(opt.optimizer_type), iteration), path)
    print(f"\n[ITER {iteration}] Saving Checkpoint: {path}")

def scalar_float(value):
    if torch.is_tensor(value):
        return float(value.detach().item())
    return float(value)

def finite_float(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        value = value.detach()
        if value.numel() == 0:
            return None
        value = value.item()
    value = float(value)
    if not np.isfinite(value):
        return None
    return value

def prefixed_stats(prefix, stats):
    output = {}
    for key, value in stats.items():
        output[f"{prefix}_{key}"] = value
    return output

def prefixed_numeric_stats(prefix, stats):
    output = {}
    for key, value in stats.items():
        if isinstance(value, bool):
            output[f"{prefix}_{key}"] = int(value)
        elif isinstance(value, (int, float)) and value is not None and np.isfinite(float(value)):
            output[f"{prefix}_{key}"] = float(value)
    return output

def tensor_distribution_stats(tensor):
    tensor = tensor.detach()
    if tensor.numel() == 0:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "p01": None,
            "p10": None,
            "median": None,
            "p90": None,
            "p99": None,
            "max": None,
        }

    flat = tensor.float().reshape(-1)
    quantiles = torch.quantile(flat, torch.tensor([0.01, 0.10, 0.50, 0.90, 0.99], device=flat.device))
    return {
        "count": int(flat.numel()),
        "mean": float(flat.mean().item()),
        "std": float(flat.std(unbiased=False).item()),
        "min": float(flat.min().item()),
        "p01": float(quantiles[0].item()),
        "p10": float(quantiles[1].item()),
        "median": float(quantiles[2].item()),
        "p90": float(quantiles[3].item()),
        "p99": float(quantiles[4].item()),
        "max": float(flat.max().item()),
    }

def opacity_diagnostics(gaussians):
    opacity = gaussians.get_opacity.detach()
    stats = tensor_distribution_stats(opacity)
    if opacity.numel() == 0:
        stats.update({
            "gt_0_001": 0,
            "gt_0_01": 0,
            "gt_0_1": 0,
            "gt_0_5": 0,
        })
        return stats

    stats.update({
        "gt_0_001": int((opacity > 0.001).sum().item()),
        "gt_0_01": int((opacity > 0.01).sum().item()),
        "gt_0_1": int((opacity > 0.1).sum().item()),
        "gt_0_5": int((opacity > 0.5).sum().item()),
    })
    return stats

def xyz_movement_diagnostics(current_xyz, reference_xyz):
    if reference_xyz is None or current_xyz.numel() == 0 or reference_xyz.numel() == 0:
        return {
            "matched_count": 0,
            "mean": None,
            "median": None,
            "p90": None,
            "p99": None,
            "max": None,
            "count_delta": int(current_xyz.shape[0] - reference_xyz.shape[0]) if reference_xyz is not None else None,
        }

    matched_count = min(current_xyz.shape[0], reference_xyz.shape[0])
    displacement = current_xyz[:matched_count].detach() - reference_xyz[:matched_count]
    distance = torch.linalg.norm(displacement.float(), dim=1)
    stats = tensor_distribution_stats(distance)
    return {
        "matched_count": matched_count,
        "mean": stats["mean"],
        "median": stats["median"],
        "p90": stats["p90"],
        "p99": stats["p99"],
        "max": stats["max"],
        "count_delta": int(current_xyz.shape[0] - reference_xyz.shape[0]),
    }

def json_ready(value):
    if isinstance(value, dict):
        return {key: json_ready(val) for key, val in value.items() if not key.startswith("_")}
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    if isinstance(value, tuple):
        return [json_ready(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if torch.is_tensor(value):
        return None
    return value

def diagnostics_curve_fieldnames(rows):
    base_fields = [
        "iteration",
        "train_loss",
        "l1_loss",
        "train_ssim",
        "train_psnr",
        "lr_xyz",
        "num_gaussians",
        "active_reset_ids",
        "new_reset_event_ids",
        "new_reset_event_types",
        "test_psnr",
        "test_ssim",
        "test_lpips",
        "test_l1",
    ]
    extra_fields = []
    for row in rows:
        for key in row.keys():
            if key not in base_fields and key not in extra_fields:
                extra_fields.append(key)
    return base_fields + extra_fields

def write_diagnostics_files(model_path, diagnostics):
    if not diagnostics.get("enabled", False):
        return

    json_path = os.path.join(model_path, "diagnostics.json")
    curve_path = os.path.join(model_path, "diagnostics_curve.csv")

    public_diagnostics = {
        key: json_ready(value)
        for key, value in diagnostics.items()
        if key not in {"active_events"} and not key.startswith("_")
    }
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(public_diagnostics, handle, indent=2, sort_keys=True)

    curve_rows = diagnostics.get("curve", [])
    if curve_rows:
        fieldnames = diagnostics_curve_fieldnames(curve_rows)
        with open(curve_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(curve_rows)

def flattened_event_row(event):
    row = {
        "event_id": event.get("id"),
        "event_iteration": event.get("iteration"),
        "event_types": " ".join(event.get("types", [])),
        "pre_loss": event.get("pre_loss"),
        "baseline_loss_prev100": event.get("baseline_loss_prev100"),
        "max_loss_after_reset": event.get("max_loss_after_reset"),
        "max_loss_iteration": event.get("max_loss_iteration"),
        "loss_spike_height": event.get("loss_spike_height"),
        "loss_spike_ratio": event.get("loss_spike_ratio"),
        "recovery_iteration": event.get("recovery_iteration"),
        "recovery_iterations": event.get("recovery_iterations"),
        "num_gaussians_at_reset": event.get("num_gaussians_at_reset"),
        "adam_state_reset_entries": event.get("adam_state_reset_entries"),
        "adam_partial_reset_mode": event.get("adam_partial_reset_mode"),
        "adam_partial_reset_entries": event.get("adam_partial_reset_entries"),
    }
    for prefix, stats in [
        ("opacity_before", event.get("opacity_before", {})),
        ("opacity_after", event.get("opacity_after", {})),
    ]:
        for key, value in stats.items():
            row[f"{prefix}_{key}"] = value
    for offset, movement in event.get("movement", {}).items():
        for key, value in movement.items():
            row[f"xyz_movement_{offset}_{key}"] = value
    return row

def wandb_table_from_rows(rows):
    if not rows:
        return None
    columns = []
    for row in rows:
        for key in row.keys():
            if key not in columns:
                columns.append(key)
    data = [[row.get(column) for column in columns] for row in rows]
    return wandb.Table(columns=columns, data=data)

def diagnostic_event_wandb_log(event):
    prefix = f"diagnostics/reset_{event['id']}"
    log = {
        f"{prefix}/iteration": int(event["iteration"]),
        f"{prefix}/num_gaussians_at_reset": int(event["num_gaussians_at_reset"]),
        f"{prefix}/type_learning_rate_reset": int(any("learning_rate_reset" in item for item in event["types"])),
        f"{prefix}/type_opacity_reset": int(any("opacity_reset" in item for item in event["types"])),
        f"{prefix}/type_adam_state_reset": int(any("adam_state_reset" in item for item in event["types"])),
        f"{prefix}/type_adam_partial_reset": int(any("adam_partial_reset" in item for item in event["types"])),
    }
    if event.get("pre_loss") is not None:
        log[f"{prefix}/pre_loss"] = float(event["pre_loss"])
    if event.get("baseline_loss_prev100") is not None:
        log[f"{prefix}/baseline_loss_prev100"] = float(event["baseline_loss_prev100"])
    if event.get("adam_state_reset_entries") is not None:
        log[f"{prefix}/adam_state_reset_entries"] = int(event["adam_state_reset_entries"])
    if event.get("adam_partial_reset_entries") is not None:
        log[f"{prefix}/adam_partial_reset_entries"] = int(event["adam_partial_reset_entries"])
    log.update(prefixed_numeric_stats(f"{prefix}/opacity_before", event.get("opacity_before", {})))
    if event.get("opacity_after") is not None:
        log.update(prefixed_numeric_stats(f"{prefix}/opacity_after", event.get("opacity_after", {})))
    return log

def diagnostic_event_status_wandb_log(event, iteration, train_loss):
    prefix = f"diagnostics/reset_{event['id']}"
    log = {
        f"{prefix}/age": int(iteration - event["iteration"]),
        f"{prefix}/current_loss": float(train_loss),
    }
    for key in ["max_loss_after_reset", "loss_spike_height", "loss_spike_ratio", "recovery_iterations"]:
        value = event.get(key)
        if value is not None:
            log[f"{prefix}/{key}"] = float(value)
    return log

def build_diagnostics(args, opt):
    enabled = bool(getattr(args, "diagnostics_logging", True))
    return {
        "enabled": enabled,
        "config": {
            "reset_iteration": int(args.reset_iteration),
            "recovery_window": int(args.diagnostics_recovery_window),
            "recovery_tolerance": float(args.diagnostics_recovery_tolerance),
            "log_interval": int(args.diagnostics_log_interval),
            "write_interval": int(args.diagnostics_write_interval),
            "movement_iterations": list(args.diagnostics_movement_iterations),
            "densification_interval": int(opt.densification_interval),
            "densify_from_iter": int(opt.densify_from_iter),
            "densify_until_iter": int(opt.densify_until_iter),
            "opacity_reset_interval": int(opt.opacity_reset_interval),
            "adam_partial_reset_mode": str(args.adam_partial_reset_mode),
            "parameter_dtypes": {
                key.replace("_dtype", ""): str(getattr(opt, key, "float32")) for key in PARAMETER_DTYPE_ARGS
            },
            "fp16_parameter_adam_eps": float(getattr(opt, "parameter_adam_eps", 1e-4)),
            "features_rest_dtype": str(getattr(opt, "features_rest_dtype", "float32")),
            "features_rest_adam_eps": float(getattr(opt, "features_rest_adam_eps", 1e-15)),
            "optimizer_state_mode": str(getattr(opt, "optimizer_state_mode", "fp32")),
            "int8_adam_block_size": int(getattr(opt, "int8_adam_block_size", 2048)),
            "native_fp16_rasterization": bool(getattr(opt, "native_fp16_rasterization", False)),
            "fp16_sh_arithmetic": bool(getattr(opt, "fp16_sh_arithmetic", False)),
        },
        "events": [],
        "curve": [],
        "active_events": [],
        "final": {},
    }

def start_diagnostic_event(diagnostics, iteration, event_types, gaussians, loss_history, last_loss, opacity_before=None, opacity_after=None, extra=None):
    if not diagnostics.get("enabled", False):
        return None

    baseline_values = loss_history[-100:]
    baseline_loss = float(np.mean(baseline_values)) if baseline_values else finite_float(last_loss)
    event = {
        "id": len(diagnostics["events"]) + 1,
        "iteration": int(iteration),
        "types": list(event_types),
        "pre_loss": finite_float(last_loss),
        "baseline_loss_prev100": finite_float(baseline_loss),
        "recovery_tolerance": diagnostics["config"]["recovery_tolerance"],
        "recovery_window": diagnostics["config"]["recovery_window"],
        "num_gaussians_at_reset": int(gaussians.get_xyz.shape[0]),
        "opacity_before": opacity_before if opacity_before is not None else opacity_diagnostics(gaussians),
        "opacity_after": opacity_after,
        "loss_spike_height": None,
        "loss_spike_ratio": None,
        "max_loss_after_reset": None,
        "max_loss_iteration": None,
        "recovery_iteration": None,
        "recovery_iterations": None,
        "movement": {},
        "_xyz_reference": gaussians.get_xyz.detach().clone(),
    }
    if extra:
        event.update(extra)
    diagnostics["events"].append(event)
    diagnostics["active_events"].append(event)
    return event

def update_diagnostic_events(diagnostics, iteration, train_loss, gaussians):
    if not diagnostics.get("enabled", False):
        return {}

    wandb_log = {}
    movement_points = set(diagnostics["config"]["movement_iterations"])
    active_events = []
    for event in diagnostics["active_events"]:
        age = int(iteration - event["iteration"])
        if age < 0:
            active_events.append(event)
            continue

        baseline = event.get("baseline_loss_prev100")
        recovered_now = False
        if event["max_loss_after_reset"] is None or train_loss > event["max_loss_after_reset"]:
            event["max_loss_after_reset"] = float(train_loss)
            event["max_loss_iteration"] = int(iteration)

        if baseline is not None:
            spike = event["max_loss_after_reset"] - baseline
            event["loss_spike_height"] = float(spike)
            event["loss_spike_ratio"] = float(event["max_loss_after_reset"] / baseline) if baseline > 0 else None
            recovery_threshold = baseline * (1.0 + event["recovery_tolerance"])
            if event["recovery_iteration"] is None and train_loss <= recovery_threshold:
                event["recovery_iteration"] = int(iteration)
                event["recovery_iterations"] = int(age)
                recovered_now = True

        if age in movement_points:
            movement = xyz_movement_diagnostics(gaussians.get_xyz, event.get("_xyz_reference"))
            event["movement"][str(age)] = movement
            prefix = f"diagnostics/reset_{event['id']}/xyz_movement_{age}"
            wandb_log.update(prefixed_numeric_stats(prefix, movement))

        log_interval = diagnostics["config"]["log_interval"]
        if recovered_now or age in movement_points or (log_interval > 0 and iteration % log_interval == 0):
            wandb_log.update(diagnostic_event_status_wandb_log(event, iteration, train_loss))

        if age <= event["recovery_window"]:
            active_events.append(event)

    diagnostics["active_events"] = active_events
    if diagnostics["active_events"]:
        wandb_log["diagnostics/active_reset_events"] = len(diagnostics["active_events"])
    return wandb_log

def append_diagnostics_curve_row(diagnostics, iteration, train_loss, l1_value, ssim_value, train_psnr_value, current_lr, gaussians, active_events, new_events, validation_log=None):
    if not diagnostics.get("enabled", False):
        return

    log_interval = diagnostics["config"]["log_interval"]
    movement_points = set(diagnostics["config"]["movement_iterations"])
    movement_due = any(int(iteration - event["iteration"]) in movement_points for event in active_events)
    validation_due = bool(validation_log and any(key in validation_log for key in ["test/psnr", "test/ssim", "test/lpips", "test/l1"]))
    should_log = (
        log_interval > 0
        and iteration % log_interval == 0
    ) or bool(new_events) or movement_due or validation_due
    if not should_log:
        return

    row = {
        "iteration": int(iteration),
        "train_loss": finite_float(train_loss),
        "l1_loss": finite_float(l1_value),
        "train_ssim": finite_float(ssim_value),
        "train_psnr": finite_float(train_psnr_value),
        "lr_xyz": finite_float(current_lr),
        "num_gaussians": int(gaussians.get_xyz.shape[0]),
        "active_reset_ids": " ".join(str(event["id"]) for event in active_events),
        "new_reset_event_ids": " ".join(str(event["id"]) for event in new_events),
        "new_reset_event_types": ";".join("+".join(event["types"]) for event in new_events),
    }
    opacity_stats = opacity_diagnostics(gaussians)
    row.update(prefixed_stats("opacity", opacity_stats))
    if validation_log:
        for key in ["test/psnr", "test/ssim", "test/lpips", "test/l1"]:
            if key in validation_log:
                row[key.replace("/", "_")] = finite_float(validation_log[key])

    diagnostics["curve"].append(row)

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, websockets):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(
        dataset.sh_degree,
        opt.optimizer_type,
        features_rest_dtype=opt.features_rest_dtype,
        xyz_dtype=opt.xyz_dtype,
        features_dc_dtype=opt.features_dc_dtype,
        opacity_dtype=opt.opacity_dtype,
        scaling_dtype=opt.scaling_dtype,
        rotation_dtype=opt.rotation_dtype,
        native_fp16_rasterization=opt.native_fp16_rasterization,
        fp16_sh_arithmetic=opt.fp16_sh_arithmetic,
    )
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)
    precision = gaussians.precision_diagnostics()
    storage_summary = " ".join(
        "{}={}".format(name, dtype)
        for name, dtype in precision["parameter_storage_dtypes"].items()
    )
    cast_summary = ",".join(
        name for name, enabled in precision["parameter_rasterizer_casts"].items() if enabled
    ) or "none"
    print(
        "[Precision] storage=({}) rasterizer={} casts={} optimizer_state={} first_moment={} block_size={} native_fp16_rasterization={} fp16_sh_arithmetic={} effective={} main_eps_by_group={} fp16_main_eps={:.3g} sh_adam_eps={:.3g}".format(
            storage_summary,
            precision["features_rest_rasterizer_dtype"],
            cast_summary,
            precision["optimizer_state_mode"],
            precision["first_moment_storage_by_group"],
            precision["int8_adam_block_size"],
            precision["native_fp16_rasterization"],
            precision["fp16_sh_arithmetic"],
            precision["fp16_sh_arithmetic_effective"],
            precision["parameter_adam_eps_by_group"],
            precision["parameter_adam_eps"],
            precision["features_rest_adam_eps"],
        )
    )

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = scene.getTrainCameras().copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))

    # record time
    optim_start = torch.cuda.Event(enable_timing=True)
    optim_end = torch.cuda.Event(enable_timing=True)
    total_time = 0.0
    memory_samples = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    bg = torch.rand((3), device="cuda") if opt.random_background else background
    opacity_lr_reset_base = None
    diagnostics = build_diagnostics(args, opt)
    loss_history = []
    last_loss_value = None

    for iteration in range(first_iter, opt.iterations + 1):
        new_diagnostic_events = []

        if websockets:
            if network_gui_ws.curr_id >= 0 and network_gui_ws.curr_id < len(scene.getTrainCameras()):
                cam = scene.getTrainCameras()[network_gui_ws.curr_id]
                net_image = render_fastgs(cam, gaussians, pipe, background, opt.mult, 1.0)["render"]
                network_gui_ws.latest_width = cam.image_width
                network_gui_ws.latest_height = cam.image_height
                network_gui_ws.latest_result = net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())

        iter_start.record()

        densification_opacity_reset_due = (
            iteration < opt.densify_until_iter
            and (
                iteration % opt.opacity_reset_interval == 0
                or (dataset.white_background and iteration == opt.densify_from_iter)
            )
        )
        lr_reset_on_opacity_reset_due = (
            args.learning_rate_reset_on_opacity_reset
            and densification_opacity_reset_due
            and (
                not args.learning_rate_reset_on_opacity_reset_iterations
                or iteration in args.learning_rate_reset_on_opacity_reset_iterations
            )
        )
        if lr_reset_on_opacity_reset_due:
            opacity_lr_reset_base = iteration - 1

        boundary_lr_reset_due = (
            args.learning_rate_reset
            and iteration == args.reset_iteration + 1
            and first_iter <= args.reset_iteration + 1
        )
        # This is separate from the standard densification-stage opacity reset.
        boundary_opacity_reset_due = (
            ((args.opacity_reset_on_lr_reset and args.learning_rate_reset) or args.opacity_reset_at_reset_iteration)
            and iteration == args.reset_iteration + 1
            and first_iter <= args.reset_iteration + 1
        )
        boundary_opacity_before = None
        boundary_opacity_after = None
        if boundary_opacity_reset_due:
            boundary_opacity_before = opacity_diagnostics(gaussians)
            gaussians.reset_opacity_to(args.opacity_reset_value)
            boundary_opacity_after = opacity_diagnostics(gaussians)

        adam_state_reset_due = (
            args.adam_state_reset_at_reset_iteration
            and opt.optimizer_type == "default"
            and iteration == args.reset_iteration + 1
            and first_iter <= args.reset_iteration + 1
        )
        adam_partial_reset_due = (
            args.adam_partial_reset_mode != "none"
            and opt.optimizer_type == "default"
            and iteration == args.reset_iteration + 1
            and first_iter <= args.reset_iteration + 1
        )
        adam_state_reset_count = 0
        if adam_state_reset_due:
            adam_state_reset_count = gaussians.reset_adam_state()
            print(f"\n[ITER {iteration}] Reset Adam optimizer state entries: {adam_state_reset_count}")
        adam_partial_reset_count = 0
        if adam_partial_reset_due:
            adam_partial_reset_count = gaussians.reset_adam_state_partial(args.adam_partial_reset_mode)
            print(f"\n[ITER {iteration}] Partial Adam reset mode={args.adam_partial_reset_mode} entries: {adam_partial_reset_count}")

        if boundary_lr_reset_due or boundary_opacity_reset_due or adam_state_reset_due or adam_partial_reset_due:
            event_types = []
            if boundary_lr_reset_due:
                event_types.append("learning_rate_reset_boundary")
            if boundary_opacity_reset_due:
                event_types.append("opacity_reset_boundary")
            if adam_state_reset_due:
                event_types.append("adam_state_reset_boundary")
            if adam_partial_reset_due:
                event_types.append(f"adam_partial_reset_{args.adam_partial_reset_mode}")
            event = start_diagnostic_event(
                diagnostics,
                iteration,
                event_types,
                gaussians,
                loss_history,
                last_loss_value,
                opacity_before=boundary_opacity_before,
                opacity_after=boundary_opacity_after,
                extra={
                    "adam_state_reset_entries": int(adam_state_reset_count),
                    "adam_partial_reset_mode": args.adam_partial_reset_mode if adam_partial_reset_due else "none",
                    "adam_partial_reset_entries": int(adam_partial_reset_count),
                },
            )
            if event is not None:
                new_diagnostic_events.append(event)
        
        lr_iteration = effective_schedule_iteration(iteration, args.learning_rate_reset, opacity_lr_reset_base, args.reset_iteration)
        optimizer_iteration = effective_schedule_iteration(iteration, args.optimizer_step_reset, reset_iteration=args.reset_iteration)
        current_lr = gaussians.update_learning_rate(lr_iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_indices = list(range(len(viewpoint_stack)))
        rand_idx = randint(0, len(viewpoint_indices) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)
        _ = viewpoint_indices.pop(rand_idx)

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        render_pkg = render_fastgs(viewpoint_cam, gaussians, pipe, bg, opt.mult)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        ssim_value = fast_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
        loss.backward()

        iter_end.record()

        with torch.no_grad():
            
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            iter_time = iter_start.elapsed_time(iter_end)
            # Log and save
            if iteration in testing_iterations:
                pass #print(f"Gaussian number: {gaussians._xyz.shape[0]}")
            if opt.optimizer_type == "default":
                step_iteration = iteration if args.optimizer_step_after_reset_interval > 0 else optimizer_iteration
                optimizer_step_due = iteration < opt.iterations and custom_optimizer_step_due(step_iteration, args.optimizer_step_after_reset_interval, args.reset_iteration)
            else:
                optimizer_step_due = iteration < opt.iterations
            final_prune_due = iteration in args.final_prune_iterations
            event_log = {
                "event/densify_due": int(iteration < opt.densify_until_iter and iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0),
                "event/opacity_reset_due": int(densification_opacity_reset_due),
                "event/lr_reset_boundary_due": int(boundary_lr_reset_due),
                "event/lr_boundary_opacity_reset_due": int(boundary_opacity_reset_due),
                "event/lr_reset_on_opacity_reset_due": int(lr_reset_on_opacity_reset_due),
                "event/adam_state_reset_due": int(adam_state_reset_due),
                "event/adam_state_reset_entries": int(adam_state_reset_count),
                "event/adam_partial_reset_due": int(adam_partial_reset_due),
                "event/adam_partial_reset_entries": int(adam_partial_reset_count),
                "event/final_prune_due": int(final_prune_due),
            }
            train_loss_value = float(loss.item())
            l1_value = float(Ll1.item())
            train_ssim_value = scalar_float(ssim_value)
            train_psnr_value = scalar_float(psnr(image.detach(), gt_image.detach()).mean())
            report_log = training_report(
                tb_writer,
                iteration,
                Ll1,
                loss,
                l1_loss,
                iter_time,
                testing_iterations,
                scene,
                render_fastgs,
                (pipe, background, opt.mult),
                current_lr=current_lr,
                ssim_value=ssim_value,
                visibility_filter=visibility_filter,
                radii=radii,
                lr_iteration=lr_iteration,
                optimizer_iteration=optimizer_iteration,
                optimizer_step_due=optimizer_step_due,
                event_log=event_log,
                model_log_interval=args.wandb_model_log_interval,
            )
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            if iteration in checkpoint_iterations:
                save_training_checkpoint(gaussians, opt, dataset.model_path, iteration)

            optim_start.record()
            
            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    my_viewpoint_stack = scene.getTrainCameras().copy()
                    camlist = sampling_cameras(my_viewpoint_stack)

                    # The multiview consistent densification of fastgs
                    importance_score, pruning_score = compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, opt, DENSIFY=True)                    
                    gaussians.densify_and_prune_fastgs(max_screen_size = size_threshold, 
                                                min_opacity = 0.005, 
                                                extent = scene.cameras_extent, 
                                                radii=radii,
                                                args = opt,
                                                importance_score = importance_score,
                                                pruning_score = pruning_score)

                if densification_opacity_reset_due:
                    standard_opacity_before = opacity_diagnostics(gaussians)
                    gaussians.reset_opacity()
                    standard_opacity_after = opacity_diagnostics(gaussians)
                    event_types = ["standard_opacity_reset"]
                    if lr_reset_on_opacity_reset_due:
                        event_types.append("learning_rate_reset_on_opacity_reset")
                    event = start_diagnostic_event(
                        diagnostics,
                        iteration,
                        event_types,
                        gaussians,
                        loss_history,
                        last_loss_value,
                        opacity_before=standard_opacity_before,
                        opacity_after=standard_opacity_after,
                    )
                    if event is not None:
                        new_diagnostic_events.append(event)
            # if (iteration-1) % 500 == 0 and iteration > 3000 and iteration<16000:
            #     gaussians.gradient_aware_prune(0.12)
            # if (not args.lottery_rewind) and (iteration-1) % 500 == 0 and iteration > 5000:
            #     gaussians.gradient_aware_prune(0.07)
            # if (iteration-1) % 25 == 0 and iteration > 3000 and iteration<10000:
            #     gaussians.gradient_aware_prune(0.017)
            # if (iteration-1) % 25 == 0 and iteration > 10000 and iteration<23000:
            #     gaussians.gradient_aware_prune(0.02)
            #if (iteration-1) % 50 == 0 and iteration > 20000:
            #    gaussians.gradient_aware_prune(0.03)
            #if (iteration+1) % 100 == 0 and iteration > 14500:
            #    gaussians.gradient_aware_prune(0.10)
            # The multiview consistent pruning of fastgs. We do it every 3k iterations after 15k
            # In this stage, the model converge basically. So we can prune more aggressively without degrading rendering quality.
            # You can check the rendering results of 20K iterations in arxiv version (https://arxiv.org/abs/2511.04283), the rendering quality is already very good.
            if iteration in args.final_prune_iterations:
                my_viewpoint_stack = scene.getTrainCameras().copy()
                camlist = sampling_cameras(my_viewpoint_stack)

                _, pruning_score = compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, opt)                    
                gaussians.final_prune_fastgs(min_opacity = args.final_prune_min_opacity, pruning_score = pruning_score)
        
            # Optimization step
            if iteration < opt.iterations:
                if opt.optimizer_type == "default":
                    if args.optimizer_step_after_reset_interval > 0:
                        gaussians.optimizer_step_after_reset_interval(iteration, args.optimizer_step_after_reset_interval, args.reset_iteration)
                    else:
                        gaussians.optimizer_step(optimizer_iteration)
                    
                elif opt.optimizer_type == "sparse_adam":
                    visible = radii > 0
                    gaussians.optimizer.step(visible, radii.shape[0])
                    gaussians.optimizer.zero_grad(set_to_none = True)
            # record time
            optim_end.record()
            torch.cuda.synchronize()
            optim_time = optim_start.elapsed_time(optim_end)
            total_time += (iter_time + optim_time) / 1e3
            if torch.cuda.is_available():
                memory_samples.append({
                    "allocated_mb": float(torch.cuda.memory_allocated() / (1024 ** 2)),
                    "reserved_mb": float(torch.cuda.memory_reserved() / (1024 ** 2)),
                })

            diagnostic_wandb_log = update_diagnostic_events(diagnostics, iteration, train_loss_value, gaussians)
            for event in new_diagnostic_events:
                diagnostic_wandb_log.update(diagnostic_event_wandb_log(event))
            append_diagnostics_curve_row(
                diagnostics,
                iteration,
                train_loss_value,
                l1_value,
                train_ssim_value,
                train_psnr_value,
                current_lr,
                gaussians,
                diagnostics.get("active_events", []),
                new_diagnostic_events,
                validation_log=report_log,
            )
            if diagnostic_wandb_log and wandb.run is not None:
                wandb.log(diagnostic_wandb_log, step=iteration)
            if diagnostics.get("enabled", False) and args.diagnostics_write_interval > 0 and iteration % args.diagnostics_write_interval == 0:
                write_diagnostics_files(dataset.model_path, diagnostics)

            loss_history.append(train_loss_value)
            last_loss_value = train_loss_value

    # scene.save(iteration)
    print(f"Gaussian number: {gaussians._xyz.shape[0]}")
    print(f"Training time: {total_time}")
    memory_summary = {}
    if torch.cuda.is_available():
        memory_summary = {
            "peak_allocated_mb": float(torch.cuda.max_memory_allocated() / (1024 ** 2)),
            "peak_reserved_mb": float(torch.cuda.max_memory_reserved() / (1024 ** 2)),
        }
        if memory_samples:
            memory_summary.update({
                "avg_allocated_mb": float(np.mean([sample["allocated_mb"] for sample in memory_samples])),
                "avg_reserved_mb": float(np.mean([sample["reserved_mb"] for sample in memory_samples])),
            })
    precision_summary = gaussians.precision_diagnostics()
    if diagnostics.get("enabled", False):
        diagnostics["final"] = {
            "num_gaussians": int(gaussians._xyz.shape[0]),
            "training_time_sec": float(total_time),
            "final_opacity": opacity_diagnostics(gaussians),
            "memory": memory_summary,
            "precision": precision_summary,
        }
        write_diagnostics_files(dataset.model_path, diagnostics)
        if wandb.run is not None:
            try:
                event_rows = [flattened_event_row(event) for event in diagnostics["events"]]
                event_table = wandb_table_from_rows(event_rows)
                if event_table is not None:
                    wandb.log({"diagnostics/reset_events_table": event_table}, step=opt.iterations)
                curve_table = wandb_table_from_rows(diagnostics.get("curve", []))
                if curve_table is not None:
                    wandb.log({"diagnostics/curve_table": curve_table}, step=opt.iterations)
                for event in diagnostics["events"]:
                    prefix = f"diagnostics/reset_{event['id']}"
                    wandb.summary[f"{prefix}/iteration"] = int(event["iteration"])
                    wandb.summary[f"{prefix}/types"] = "+".join(event["types"])
                    if event.get("pre_loss") is not None:
                        wandb.summary[f"{prefix}/pre_loss"] = float(event["pre_loss"])
                    if event.get("baseline_loss_prev100") is not None:
                        wandb.summary[f"{prefix}/baseline_loss_prev100"] = float(event["baseline_loss_prev100"])
                    if event.get("max_loss_after_reset") is not None:
                        wandb.summary[f"{prefix}/max_loss_after_reset"] = float(event["max_loss_after_reset"])
                    if event.get("loss_spike_height") is not None:
                        wandb.summary[f"{prefix}/loss_spike_height"] = float(event["loss_spike_height"])
                    if event.get("loss_spike_ratio") is not None:
                        wandb.summary[f"{prefix}/loss_spike_ratio"] = float(event["loss_spike_ratio"])
                    if event.get("recovery_iterations") is not None:
                        wandb.summary[f"{prefix}/recovery_iterations"] = int(event["recovery_iterations"])
                    for key, value in prefixed_numeric_stats(f"{prefix}/opacity_before", event.get("opacity_before", {})).items():
                        wandb.summary[key] = value
                    if event.get("opacity_after") is not None:
                        for key, value in prefixed_numeric_stats(f"{prefix}/opacity_after", event.get("opacity_after", {})).items():
                            wandb.summary[key] = value
                    movement = event.get("movement", {})
                    if movement:
                        last_key = sorted(movement.keys(), key=lambda value: int(value))[-1]
                        last_movement = movement[last_key]
                        if last_movement.get("mean") is not None:
                            wandb.summary[f"{prefix}/xyz_movement_{last_key}_mean"] = float(last_movement["mean"])
                        if last_movement.get("median") is not None:
                            wandb.summary[f"{prefix}/xyz_movement_{last_key}_median"] = float(last_movement["median"])
            except Exception as exc:
                print(f"[WARN] Failed to write final diagnostics to W&B: {exc}")
    if wandb.run is not None:
        wandb.summary["final/num_gaussians"] = int(gaussians._xyz.shape[0])
        wandb.summary["performance/training_time_sec"] = float(total_time)
        for key, value in memory_summary.items():
            wandb.summary[f"memory/{key}"] = value
        for key, value in precision_summary.items():
            if isinstance(value, dict):
                for subkey, subvalue in value.items():
                    wandb.summary[f"precision/{key}/{subkey}"] = subvalue
            else:
                wandb.summary[f"precision/{key}"] = value
    
def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str)
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(
    tb_writer,
    iteration,
    Ll1,
    loss,
    l1_loss,
    elapsed,
    testing_iterations,
    scene : Scene,
    renderFunc,
    renderArgs,
    current_lr=None,
    ssim_value=None,
    visibility_filter=None,
    radii=None,
    lr_iteration=None,
    optimizer_iteration=None,
    optimizer_step_due=None,
    event_log=None,
    model_log_interval=100,
):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)
    wandb_log = {
        "train/l1_loss": float(Ll1.item()),
        "train/total_loss": float(loss.item()),
        "performance/iteration_time_ms": float(elapsed),
        "model/num_gaussians": int(scene.gaussians.get_xyz.shape[0]),
        "model/active_sh_degree": int(scene.gaussians.active_sh_degree),
        "model/optimizer_type": scene.gaussians.optimizer_type,
    }
    if ssim_value is not None:
        ssim_float = scalar_float(ssim_value)
        wandb_log["train/ssim"] = ssim_float
        wandb_log["train/dssim_loss"] = 1.0 - ssim_float
    if current_lr is not None:
        wandb_log["train/lr_xyz"] = float(current_lr)
    if lr_iteration is not None:
        wandb_log["schedule/lr_iteration"] = int(lr_iteration)
    if optimizer_iteration is not None:
        wandb_log["schedule/optimizer_iteration"] = int(optimizer_iteration)
    if optimizer_step_due is not None:
        wandb_log["schedule/optimizer_step_due"] = int(optimizer_step_due)
    if event_log:
        wandb_log.update(event_log)
    if visibility_filter is not None:
        visible_splats = int(visibility_filter.shape[0])
        total_splats = int(radii.numel()) if radii is not None else int(scene.gaussians.get_xyz.shape[0])
        wandb_log["render/visible_splats"] = visible_splats
        wandb_log["render/visible_ratio"] = visible_splats / max(total_splats, 1)
        if radii is not None and visible_splats > 0:
            visible_radii = radii[visibility_filter].detach()
            wandb_log["render/radii_mean"] = float(visible_radii.float().mean().item())
            wandb_log["render/radii_max"] = float(visible_radii.float().max().item())

    if model_log_interval and model_log_interval > 0 and (iteration % model_log_interval == 0 or iteration in testing_iterations):
        try:
            opacity = scene.gaussians.get_opacity.detach()
            if opacity.numel() > 0:
                wandb_log["model/opacity_mean"] = float(opacity.mean().item())
                wandb_log["model/opacity_min"] = float(opacity.min().item())
                wandb_log["model/opacity_max"] = float(opacity.max().item())
                wandb_log["model/visible_gaussians"] = int((opacity > 0).sum().item())
                wandb_log["model/opacity_gt_0_01"] = int((opacity > 0.01).sum().item())
                wandb_log["model/opacity_gt_0_1"] = int((opacity > 0.1).sum().item())
            scaling = scene.gaussians.get_scaling.detach()
            if scaling.numel() > 0:
                wandb_log["model/scaling_mean"] = float(scaling.mean().item())
                wandb_log["model/scaling_max"] = float(scaling.max().item())
            if torch.cuda.is_available():
                wandb_log["memory/cuda_allocated_mb"] = float(torch.cuda.memory_allocated() / (1024 ** 2))
                wandb_log["memory/cuda_reserved_mb"] = float(torch.cuda.memory_reserved() / (1024 ** 2))
        except Exception:
            pass
    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, )
                              #{'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test, ssim_test, lpips_test = 0.0, 0.0, 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                    ssim_test += fast_ssim(image.unsqueeze(0), gt_image.unsqueeze(0)).mean().double()
                    lpips_test += lpips(image, gt_image, net_type='vgg').mean().double()
                psnr_test /= len(config['cameras'])
                ssim_test /= len(config['cameras'])
                lpips_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                wandb_log.update({
                    f"{config['name']}/l1": float(l1_test),
                    f"{config['name']}/psnr": float(psnr_test),
                    f"{config['name']}/ssim": float(ssim_test),
                    f"{config['name']}/lpips": float(lpips_test),
                })          
                if wandb.run is not None:
                    psnr_float = float(psnr_test)
                    ssim_float = float(ssim_test)
                    lpips_float = float(lpips_test)
                    l1_float = float(l1_test)
                    wandb.summary[f"last/{config['name']}_l1"] = l1_float
                    wandb.summary[f"last/{config['name']}_psnr"] = psnr_float
                    wandb.summary[f"last/{config['name']}_ssim"] = ssim_float
                    wandb.summary[f"last/{config['name']}_lpips"] = lpips_float
                    best_psnr_key = f"best/{config['name']}_psnr"
                    best_ssim_key = f"best/{config['name']}_ssim"
                    best_lpips_key = f"best/{config['name']}_lpips"
                    if wandb.summary.get(best_psnr_key) is None or psnr_float > wandb.summary[best_psnr_key]:
                        wandb.summary[best_psnr_key] = psnr_float
                    if wandb.summary.get(best_ssim_key) is None or ssim_float > wandb.summary[best_ssim_key]:
                        wandb.summary[best_ssim_key] = ssim_float
                    if wandb.summary.get(best_lpips_key) is None or lpips_float < wandb.summary[best_lpips_key]:
                        wandb.summary[best_lpips_key] = lpips_float
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - ssim', ssim_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - lpips', lpips_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()
    wandb.log(wandb_log, step=iteration)
    return wandb_log

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    checkpointuse = "output/garden/ckpt_10k_rewind_iter_0_1.pt"
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[30_000])#list(range(1000, 30001, 1000)))
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--websockets", action='store_true', default=False)
    parser.add_argument("--benchmark_dir", type=str, default=None)
    parser.add_argument("--lottery_rewind", action="store_true", default= False)
    # learning rate reset: provide both enable/disable flags (default disabled to match original FastGS)
    parser.add_argument('--learning_rate_reset', dest='learning_rate_reset', action='store_true', help='Enable learning rate reset behavior at --reset_iteration')
    parser.add_argument('--no-learning_rate_reset', dest='learning_rate_reset', action='store_false', help='Disable learning rate reset behavior at --reset_iteration')
    parser.set_defaults(learning_rate_reset=False)
    # optimizer step reset: provide both enable/disable flags (default disabled to match original FastGS)
    parser.add_argument('--optimizer_step_reset', dest='optimizer_step_reset', action='store_true', help='Enable optimizer step reset behavior at --reset_iteration')
    parser.add_argument('--no-optimizer_step_reset', dest='optimizer_step_reset', action='store_false', help='Disable optimizer step reset behavior at --reset_iteration')
    parser.set_defaults(optimizer_step_reset=False)
    parser.add_argument("--reset_iteration", type=int, default=DEFAULT_RESET_ITERATION, help="Iteration after which boundary reset mechanisms begin")
    parser.add_argument(
        "--reset_mode",
        type=str,
        default="auto",
        choices=[
            "auto",
            "both",
            "none",
            "lr_only",
            "opt_only",
            "no_reset",
            "opacity_only",
            "adam_only",
            "opacity_lr",
            "opacity_adam",
            "lr_adam",
            "opacity_lr_adam",
        ],
        help="Human-readable reset mode label for logging",
    )
    parser.add_argument("--iteration", type=int, default=1)
    parser.add_argument("--wandb_project", type=str, default="FastGS", help="WandB project name")
    parser.add_argument("--wandb_group", type=str, default=None, help="Optional wandb group name to group runs in the dashboard")
    parser.add_argument("--wandb_tags", nargs="+", type=str, default=None, help="Optional wandb tags")
    parser.add_argument("--wandb_model_log_interval", type=int, default=100, help="Iterations between heavier WandB model-stat logs; set 0 to disable")
    parser.add_argument("--final_prune_iterations", nargs="*", type=int, default=[18_000, 21_000, 24_000, 27_000], help="Iterations at which to run final FastGS pruning; pass the flag with no values to disable")
    parser.add_argument("--final_prune_min_opacity", type=float, default=0.1, help="Opacity threshold used by final FastGS pruning")
    parser.add_argument("--pruning_schedule_name", type=str, default="fastgs_default_18_21_24_27", help="Human-readable pruning schedule label for logging")
    parser.add_argument("--opacity_reset_on_lr_reset", action="store_true", default=False, help="Reset all opacities when the learning-rate reset schedule starts after --reset_iteration")
    parser.add_argument("--opacity_reset_at_reset_iteration", action="store_true", default=False, help="Reset all opacities once after --reset_iteration even when learning-rate reset is disabled")
    parser.add_argument("--opacity_reset_value", type=float, default=0.1, help="Activated opacity value used by --opacity_reset_on_lr_reset")
    parser.add_argument("--learning_rate_reset_on_opacity_reset", action="store_true", default=False, help="Restart the LR schedule whenever the standard densification-stage opacity reset runs")
    parser.add_argument("--learning_rate_reset_on_opacity_reset_iterations", nargs="*", type=int, default=[], help="Optional opacity-reset iterations that should also restart LR; empty means every opacity reset")
    parser.add_argument("--adam_state_reset_at_reset_iteration", action="store_true", default=False, help="Clear Adam first/second moments and step counters once after --reset_iteration")
    parser.add_argument("--adam_partial_reset_mode", type=str, default="none", choices=ADAM_PARTIAL_RESET_MODES, help="Partially reset or decay selected Adam state once after --reset_iteration")
    parser.add_argument("--optimizer_step_after_reset_interval", type=int, default=0, help="If >0, keep default optimizer steps through --reset_iteration, then step optimizer every N iterations after --reset_iteration")
    parser.add_argument("--diagnostics_logging", dest="diagnostics_logging", action="store_true", help="Write reset recovery diagnostics JSON/CSV into the model folder")
    parser.add_argument("--no-diagnostics_logging", dest="diagnostics_logging", action="store_false", help="Disable reset recovery diagnostics JSON/CSV")
    parser.set_defaults(diagnostics_logging=True)
    parser.add_argument("--diagnostics_log_interval", type=int, default=100, help="Iterations between sampled rows in diagnostics_curve.csv")
    parser.add_argument("--diagnostics_write_interval", type=int, default=1000, help="Iterations between diagnostics file writes; set 0 to write only at the end")
    parser.add_argument("--diagnostics_recovery_window", type=int, default=1000, help="Iterations after each reset to track loss recovery")
    parser.add_argument("--diagnostics_recovery_tolerance", type=float, default=0.05, help="Recovery threshold relative to pre-reset loss baseline")
    parser.add_argument("--diagnostics_movement_iterations", nargs="*", type=int, default=[100, 500, 1000], help="Post-reset iteration offsets for XYZ movement diagnostics")
    parser.add_argument("--diagnostics_eval_interval", type=int, default=0, help="If >0, add full validation evaluations at this interval for test PSNR curves")
    parser.add_argument("--wandb_name_exclude_opt_reset", action="store_true", default=False, help="Omit optimizer reset state from the generated WandB run name")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for this training run")
    args = parser.parse_args(sys.argv[1:])
    for dtype_arg in PARAMETER_DTYPE_ARGS:
        dtype_value = str(getattr(args, dtype_arg)).lower()
        if dtype_value not in PARAMETER_DTYPE_ALIASES:
            parser.error("--{} must be one of: {}".format(dtype_arg, ", ".join(sorted(PARAMETER_DTYPE_ALIASES))))
        setattr(args, dtype_arg, PARAMETER_DTYPE_ALIASES[dtype_value])
    if args.parameter_adam_eps <= 0:
        args.parameter_adam_eps = 1e-4 if any(getattr(args, dtype_arg) == "float16" for dtype_arg in MAIN_PARAMETER_DTYPE_ARGS) else 1e-15
    if args.features_rest_adam_eps <= 0:
        args.features_rest_adam_eps = 1e-4 if args.features_rest_dtype == "float16" else 1e-15
    if args.optimizer_type == "sparse_adam" and any(getattr(args, dtype_arg) != "float32" for dtype_arg in PARAMETER_DTYPE_ARGS):
        parser.error("FP16 Gaussian parameter dtypes are only supported with --optimizer_type default")
    args.optimizer_state_mode = str(args.optimizer_state_mode).lower()
    if args.optimizer_state_mode not in ("fp32", "int8_first_moment"):
        parser.error("--optimizer_state_mode must be fp32 or int8_first_moment")
    if args.int8_adam_block_size <= 0:
        parser.error("--int8_adam_block_size must be positive")
    if args.optimizer_state_mode == "int8_first_moment":
        if args.optimizer_type != "default":
            parser.error("int8_first_moment currently requires --optimizer_type default")
        if any(getattr(args, dtype_arg) != "float32" for dtype_arg in PARAMETER_DTYPE_ARGS):
            parser.error("int8_first_moment keeps FP32 masters and requires every --*_dtype to be float32")
    args.final_prune_iterations = sorted(set(args.final_prune_iterations))
    args.learning_rate_reset_on_opacity_reset_iterations = sorted(set(args.learning_rate_reset_on_opacity_reset_iterations))
    args.diagnostics_movement_iterations = sorted(set(args.diagnostics_movement_iterations))
    if args.diagnostics_eval_interval > 0:
        diagnostic_test_iterations = list(range(args.diagnostics_eval_interval, args.iterations + 1, args.diagnostics_eval_interval))
        args.test_iterations = sorted(set(args.test_iterations + diagnostic_test_iterations + [args.iterations]))
    args.final_prune_schedule = "_".join(str(i) for i in args.final_prune_iterations) if args.final_prune_iterations else "none"
    args.save_iterations.append(args.iterations)
    if args.reset_mode == "auto":
        args.reset_mode = infer_reset_mode(args.learning_rate_reset, args.optimizer_step_reset)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet, args.seed)
    scene_name = os.path.basename(
    os.path.normpath(args.source_path)
    ) if args.source_path else "unknown_scene"
    args.scene_name = scene_name

    # Build a more informative run name and optional grouping/tags for the WandB dashboard
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    # try to include a short git commit if available
    git_short = None
    try:
        import subprocess
        git_short = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        git_short = None

    run_phase = "resume" if args.start_checkpoint else "train"
    run_name_parts = [scene_name, args.pruning_schedule_name, f"it{args.iterations}", run_phase, f"trial{args.iteration}", f"seed{args.seed}", args.reset_mode, f"resetit{args.reset_iteration}", f"lrreset{int(args.learning_rate_reset)}"]
    if not args.wandb_name_exclude_opt_reset:
        run_name_parts.append(f"optreset{int(args.optimizer_step_reset)}")
    if args.opacity_reset_on_lr_reset:
        run_name_parts.append(f"opacityreset{args.opacity_reset_value:g}")
    if args.learning_rate_reset_on_opacity_reset:
        run_name_parts.append("lrresetonopacityreset")
        if args.learning_rate_reset_on_opacity_reset_iterations:
            run_name_parts.append("opacitylrit" + "_".join(str(i) for i in args.learning_rate_reset_on_opacity_reset_iterations))
    if args.adam_state_reset_at_reset_iteration:
        run_name_parts.append("adamstatereset")
    if args.adam_partial_reset_mode != "none":
        run_name_parts.append(args.adam_partial_reset_mode)
    if args.optimizer_step_after_reset_interval > 0:
        run_name_parts.append(f"optstep{args.optimizer_step_after_reset_interval}")
    non_default_dtypes = [
        dtype_arg for dtype_arg in PARAMETER_DTYPE_ARGS
        if getattr(args, dtype_arg) != "float32"
    ]
    for dtype_arg in non_default_dtypes:
        run_name_parts.append(f"{dtype_arg.replace('_dtype', '')}{getattr(args, dtype_arg)}")
    if any(getattr(args, dtype_arg) != "float32" for dtype_arg in MAIN_PARAMETER_DTYPE_ARGS):
        run_name_parts.append(f"mainadam{args.parameter_adam_eps:g}")
    if args.features_rest_dtype != "float32":
        run_name_parts.append(f"frestadam{args.features_rest_adam_eps:g}")
    if args.native_fp16_rasterization:
        run_name_parts.append("nativefp16rast")
    if args.fp16_sh_arithmetic:
        run_name_parts.append("fp16shmath")
    if args.optimizer_state_mode != "fp32":
        run_name_parts.append(f"{args.optimizer_state_mode}_b{args.int8_adam_block_size}")
    run_name_parts.append(timestamp)
    if git_short:
        run_name_parts.insert(1, git_short)
    run_name = "_".join([p for p in run_name_parts if p])

    group = args.wandb_group if hasattr(args, "wandb_group") and args.wandb_group else scene_name
    # build tags list: include user tags, scene name, and reset flags
    tags_list = []
    if hasattr(args, 'wandb_tags') and args.wandb_tags:
        tags_list.extend(args.wandb_tags)
    for tag in [
        scene_name,
        args.reset_mode,
        args.pruning_schedule_name,
        f"final_prune_{args.final_prune_schedule}",
        f"trial_{args.iteration}",
        f"seed_{args.seed}",
        f"reset_iteration_{args.reset_iteration}",
        f"train_phase_{run_phase}",
        'opacity_reset_on_lr_reset' if args.opacity_reset_on_lr_reset else 'no_opacity_reset_on_lr_reset',
        'learning_rate_reset_on_opacity_reset' if args.learning_rate_reset_on_opacity_reset else 'no_learning_rate_reset_on_opacity_reset',
        "learning_rate_reset_on_opacity_reset_iterations_" + ("_".join(str(i) for i in args.learning_rate_reset_on_opacity_reset_iterations) if args.learning_rate_reset_on_opacity_reset_iterations else "all"),
        'adam_state_reset_at_reset_iteration' if args.adam_state_reset_at_reset_iteration else 'no_adam_state_reset_at_reset_iteration',
        f"adam_partial_reset_mode_{args.adam_partial_reset_mode}",
        f"opacity_reset_value_{args.opacity_reset_value:g}",
        f"optimizer_step_after_reset_interval_{args.optimizer_step_after_reset_interval}",
        f"parameter_adam_eps_{args.parameter_adam_eps:g}",
        f"xyz_dtype_{args.xyz_dtype}",
        f"features_dc_dtype_{args.features_dc_dtype}",
        f"features_rest_dtype_{args.features_rest_dtype}",
        f"features_rest_adam_eps_{args.features_rest_adam_eps:g}",
        f"optimizer_state_mode_{args.optimizer_state_mode}",
        f"int8_adam_block_size_{args.int8_adam_block_size}",
        'native_fp16_rasterization' if args.native_fp16_rasterization else 'cast_fp16_to_fp32_rasterization',
        'fp16_sh_arithmetic' if args.fp16_sh_arithmetic else 'fp32_sh_arithmetic',
        f"opacity_dtype_{args.opacity_dtype}",
        f"scaling_dtype_{args.scaling_dtype}",
        f"rotation_dtype_{args.rotation_dtype}",
        'lr_reset' if args.learning_rate_reset else 'no_lr_reset',
        'opt_step_reset' if args.optimizer_step_reset else 'no_opt_step_reset',
    ]:
        if tag not in tags_list:
            tags_list.append(tag)
    tags = tags_list

    if args.model_path:
        os.makedirs(args.model_path, exist_ok=True)
    wandb.init(
        project=args.wandb_project,
        name=run_name,
        group=group,
        tags=tags,
        config=vars(args),
        dir=args.model_path if args.model_path else None,
    )
    if(args.websockets):
        network_gui_ws.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    
    training(
        lp.extract(args), 
        op.extract(args), 
        pp.extract(args), 
        args.test_iterations, 
        args.save_iterations, 
        args.checkpoint_iterations, 
        args.start_checkpoint, 
        args.debug_from, 
        args.websockets
    )
    try:
        wandb.finish()
    except Exception as exc:
        print(f"[WARN] Failed to finish W&B run cleanly: {exc}")
    # All done
    print("\nTraining complete.")
