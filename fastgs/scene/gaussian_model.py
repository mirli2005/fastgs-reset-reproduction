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
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation, identity_gate
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation
from utils.quantized_adam import QuantizedFirstMomentAdam

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
except:
    pass

PARAMETER_DTYPES = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
}
FEATURES_REST_DTYPES = PARAMETER_DTYPES
PARAMETER_GROUPS = ("xyz", "features_dc", "features_rest", "opacity", "scaling", "rotation")
OPTIMIZER_GROUP_TO_PARAMETER = {
    "xyz": "xyz",
    "f_dc": "features_dc",
    "f_rest": "features_rest",
    "opacity": "opacity",
    "scaling": "scaling",
    "rotation": "rotation",
}


def dtype_name(dtype):
    return str(dtype).replace("torch.", "")


class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize

    def modify_functions(self):
        old_opacities = self.get_opacity.clone()
        self.opacity_activation = torch.abs
        self.inverse_opacity_activation = identity_gate
        self._opacity = self.opacity_activation(old_opacities)

    def __init__(
        self,
        sh_degree,
        optimizer_type="default",
        features_rest_dtype="float32",
        xyz_dtype="float32",
        features_dc_dtype="float32",
        opacity_dtype="float32",
        scaling_dtype="float32",
        rotation_dtype="float32",
        native_fp16_rasterization=False,
        fp16_sh_arithmetic=False,
    ):
        self.active_sh_degree = 0
        self.optimizer_type = optimizer_type
        self.max_sh_degree = sh_degree  
        self.parameter_dtypes = {
            "xyz": self._resolve_parameter_dtype(xyz_dtype, "xyz_dtype"),
            "features_dc": self._resolve_parameter_dtype(features_dc_dtype, "features_dc_dtype"),
            "features_rest": self._resolve_parameter_dtype(features_rest_dtype, "features_rest_dtype"),
            "opacity": self._resolve_parameter_dtype(opacity_dtype, "opacity_dtype"),
            "scaling": self._resolve_parameter_dtype(scaling_dtype, "scaling_dtype"),
            "rotation": self._resolve_parameter_dtype(rotation_dtype, "rotation_dtype"),
        }
        self.features_rest_dtype = self.parameter_dtypes["features_rest"]
        self.native_fp16_rasterization = bool(native_fp16_rasterization)
        self.fp16_sh_arithmetic = bool(fp16_sh_arithmetic)
        self.parameter_adam_eps = None
        self.parameter_adam_eps_by_group = {}
        self.features_rest_adam_eps = None
        self.optimizer_state_mode = "fp32"
        self.int8_adam_block_size = 2048
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.xyz_gradient_accum_abs = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.shoptimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.setup_functions()

    @staticmethod
    def _resolve_parameter_dtype(dtype, name):
        dtype = str(dtype).lower()
        if dtype not in PARAMETER_DTYPES:
            raise ValueError(f"Unknown {name}: {dtype}")
        return PARAMETER_DTYPES[dtype]

    def _parameter_tensor(self, parameter_name, tensor):
        return tensor.to(dtype=self.parameter_dtypes[parameter_name]).contiguous()

    def _parameter(self, parameter_name, tensor):
        return nn.Parameter(self._parameter_tensor(parameter_name, tensor).requires_grad_(True))

    @staticmethod
    def _as_rasterizer_float(tensor):
        if tensor.dtype == torch.float32:
            return tensor
        return tensor.float()

    def _features_rest_tensor(self, tensor):
        return self._parameter_tensor("features_rest", tensor)

    def _features_rest_parameter(self, tensor):
        return self._parameter("features_rest", tensor)

    @staticmethod
    def _tensor_storage_bytes(tensor):
        if tensor is None or not torch.is_tensor(tensor):
            return 0
        return int(tensor.numel() * tensor.element_size())

    def precision_diagnostics(self):
        parameters = {
            "xyz": self._xyz,
            "features_dc": self._features_dc,
            "features_rest": self._features_rest,
            "opacity": self._opacity,
            "scaling": self._scaling,
            "rotation": self._rotation,
        }
        optimizer_state_bytes = 0
        optimizer_state_bytes_by_component = {
            "first_moment": 0,
            "second_moment": 0,
            "other": 0,
        }
        first_moment_storage_by_group = {}
        for opt in [self.optimizer, self.shoptimizer]:
            if opt is None or not hasattr(opt, "state"):
                continue
            for group in opt.param_groups:
                group_name = group.get("name", "unnamed")
                first_moment_storage_by_group[group_name] = (
                    "int8" if group.get("quantize_first_moment", False) else "float32"
                )
                for param in group.get("params", []):
                    state = opt.state.get(param, {})
                    for key, value in state.items():
                        value_bytes = self._tensor_storage_bytes(value)
                        optimizer_state_bytes += value_bytes
                        if key in ("exp_avg", "exp_avg_q", "exp_avg_scale"):
                            optimizer_state_bytes_by_component["first_moment"] += value_bytes
                        elif key == "exp_avg_sq":
                            optimizer_state_bytes_by_component["second_moment"] += value_bytes
                        else:
                            optimizer_state_bytes_by_component["other"] += value_bytes

        return {
            "parameter_storage_dtypes": {
                name: dtype_name(tensor.dtype) for name, tensor in parameters.items()
            },
            "parameter_rasterizer_dtype": "float32",
            "parameter_rasterizer_casts": {
                name: int(tensor.dtype != torch.float32 and not (name == "features_rest" and self.native_fp16_rasterization))
                for name, tensor in parameters.items()
            },
            "parameter_storage_mb_by_group": {
                name: self._tensor_storage_bytes(tensor) / (1024 ** 2) for name, tensor in parameters.items()
            },
            "parameter_adam_eps": self.parameter_adam_eps,
            "parameter_adam_eps_by_group": self.parameter_adam_eps_by_group,
            "optimizer_state_mode": self.optimizer_state_mode,
            "int8_adam_block_size": self.int8_adam_block_size,
            "first_moment_storage_by_group": first_moment_storage_by_group,
            "features_rest_storage_dtype": dtype_name(self._features_rest.dtype),
            "features_rest_rasterizer_dtype": dtype_name(self._features_rest.dtype) if self.native_fp16_rasterization else "float32",
            "features_rest_rasterizer_cast": int(self._features_rest.dtype != torch.float32 and not self.native_fp16_rasterization),
            "native_fp16_rasterization": int(self.native_fp16_rasterization),
            "fp16_sh_arithmetic": int(self.fp16_sh_arithmetic),
            "fp16_sh_arithmetic_effective": int(
                self.fp16_sh_arithmetic
                and self.native_fp16_rasterization
                and self._features_rest.dtype == torch.float16
            ),
            "features_rest_adam_eps": self.features_rest_adam_eps,
            "features_rest_storage_mb": self._tensor_storage_bytes(self._features_rest) / (1024 ** 2),
            "parameter_storage_mb": sum(self._tensor_storage_bytes(tensor) for tensor in parameters.values()) / (1024 ** 2),
            "optimizer_state_storage_mb": optimizer_state_bytes / (1024 ** 2),
            "optimizer_state_storage_mb_by_component": {
                name: byte_count / (1024 ** 2)
                for name, byte_count in optimizer_state_bytes_by_component.items()
            },
        }

    def capture(self, optimizer_type):
        if optimizer_type == "default":
            return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.xyz_gradient_accum_abs,
            self.denom,
            self.optimizer.state_dict(),
            self.shoptimizer.state_dict(),
            self.spatial_lr_scale,
        )
        else:
            return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.xyz_gradient_accum_abs,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )
    
    def restore(self, model_args, training_args):
        (self.active_sh_degree, 
        self._xyz, 
        self._features_dc, 
        self._features_rest,
        self._scaling, 
        self._rotation, 
        self._opacity,
        self.max_radii2D, 
        xyz_gradient_accum,
        xyz_gradient_accum_abs, 
        denom,
        opt_dict, 
        shopt_dict,
        self.spatial_lr_scale) = model_args
        self._xyz = self._parameter("xyz", self._xyz)
        self._features_dc = self._parameter("features_dc", self._features_dc)
        self._features_rest = self._features_rest_parameter(self._features_rest)
        self._scaling = self._parameter("scaling", self._scaling)
        self._rotation = self._parameter("rotation", self._rotation)
        self._opacity = self._parameter("opacity", self._opacity)
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.xyz_gradient_accum_abs = xyz_gradient_accum_abs
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)
        self.shoptimizer.load_state_dict(shopt_dict)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._as_rasterizer_float(self._scaling))
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._as_rasterizer_float(self._rotation))
    
    @property
    def get_xyz(self):
        return self._as_rasterizer_float(self._xyz)
    
    @property
    def get_features(self):
        features_dc = self.get_features_dc
        features_rest = self.get_features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_features_dc(self):
        return self._as_rasterizer_float(self._features_dc)
    
    @property
    def get_features_rest(self):
        if self.native_fp16_rasterization:
            return self._features_rest
        return self._as_rasterizer_float(self._features_rest)
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._as_rasterizer_float(self._opacity))
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._as_rasterizer_float(self._rotation))

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = self.inverse_opacity_activation(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = self._parameter("xyz", fused_point_cloud)
        self._features_dc = self._parameter("features_dc", features[:,:,0:1].transpose(1, 2))
        self._features_rest = self._features_rest_parameter(features[:,:,1:].transpose(1, 2))
        self._scaling = self._parameter("scaling", scales)
        self._rotation = self._parameter("rotation", rots)
        self._opacity = self._parameter("opacity", opacities)
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.xyz_gradient_accum_abs = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.optimizer_state_mode = str(getattr(training_args, "optimizer_state_mode", "fp32")).lower()
        self.int8_adam_block_size = int(getattr(training_args, "int8_adam_block_size", 2048))
        if self.optimizer_state_mode not in ("fp32", "int8_first_moment"):
            raise ValueError("Unknown optimizer_state_mode: {}".format(self.optimizer_state_mode))

        fp16_parameter_adam_eps = float(getattr(training_args, "parameter_adam_eps", 1e-4))
        fp32_parameter_adam_eps = 1e-15

        def main_group_eps(parameter_name):
            if self.parameter_dtypes[parameter_name] == torch.float16:
                return fp16_parameter_adam_eps
            return fp32_parameter_adam_eps

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz", "eps": main_group_eps("xyz")},
            {'params': [self._features_dc], 'lr': training_args.lowfeature_lr, "name": "f_dc", "eps": main_group_eps("features_dc")},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity", "eps": main_group_eps("opacity")},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling", "eps": main_group_eps("scaling")},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation", "eps": main_group_eps("rotation")}
        ]
        if self.optimizer_type == "sparse_adam" and any(dtype != torch.float32 for dtype in self.parameter_dtypes.values()):
            raise ValueError("FP16 Gaussian parameters are only supported with optimizer_type=default; SparseGaussianAdam uses float* CUDA updates.")

        self.parameter_adam_eps = fp16_parameter_adam_eps
        self.parameter_adam_eps_by_group = {group["name"]: float(group["eps"]) for group in l}
        self.features_rest_adam_eps = float(getattr(training_args, "features_rest_adam_eps", 1e-15))
        sh_l = [{'params': [self._features_rest], 'lr': training_args.highfeature_lr / 20.0, "name": "f_rest"}]

        if self.optimizer_type == "default":
            if self.optimizer_state_mode == "int8_first_moment":
                if any(dtype != torch.float32 for dtype in self.parameter_dtypes.values()):
                    raise ValueError("int8_first_moment requires all Gaussian parameters to remain FP32")
                protected_groups = {"xyz", "f_dc"}
                for group in l:
                    group["quantize_first_moment"] = group["name"] not in protected_groups
                    group["block_size"] = self.int8_adam_block_size
                for group in sh_l:
                    group["quantize_first_moment"] = True
                    group["block_size"] = self.int8_adam_block_size
                self.optimizer = QuantizedFirstMomentAdam(
                    l,
                    lr=0.0,
                    eps=fp32_parameter_adam_eps,
                    block_size=self.int8_adam_block_size,
                )
                self.shoptimizer = QuantizedFirstMomentAdam(
                    sh_l,
                    lr=0.0,
                    eps=self.features_rest_adam_eps,
                    block_size=self.int8_adam_block_size,
                )
            else:
                self.optimizer = torch.optim.Adam(l, lr=0.0, eps=fp32_parameter_adam_eps)
                self.shoptimizer = torch.optim.Adam(sh_l, lr=0.0, eps=self.features_rest_adam_eps)
        elif self.optimizer_type == "sparse_adam":
            self.optimizer = SparseGaussianAdam(l + sh_l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def optimizer_step(self, iteration):
        ''' An optimization schdeuler. The goal is similar to the sparse Adam of taming 3dgs.'''
        if iteration <= 15000:
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none = True)
            if iteration % 16 == 0:
                self.shoptimizer.step()
                self.shoptimizer.zero_grad(set_to_none = True)
        elif iteration <= 20000:
            if iteration % 32 ==0:
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none = True)
                self.shoptimizer.step()
                self.shoptimizer.zero_grad(set_to_none = True)
        else:
            if iteration % 64 ==0:
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none = True)
                self.shoptimizer.step()
                self.shoptimizer.zero_grad(set_to_none = True)

    def optimizer_step_after_reset_interval(self, iteration, interval, reset_iteration=15000):
        if interval <= 0 or iteration <= reset_iteration:
            self.optimizer_step(iteration)
        elif (iteration - reset_iteration) % interval == 0:
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none = True)
            self.shoptimizer.step()
            self.shoptimizer.zero_grad(set_to_none = True)

    def reset_adam_state(self):
        """Clear Adam moment estimates and step counters for all optimizers."""
        cleared_states = 0
        optimizers = [self.optimizer]
        if self.shoptimizer is not None:
            optimizers.append(self.shoptimizer)

        for opt in optimizers:
            if opt is None or not hasattr(opt, "state"):
                continue
            cleared_states += len(opt.state)
            opt.state.clear()

        return cleared_states

    def reset_adam_state_partial(self, mode):
        """Reset or decay selected Adam state fields for selected parameter groups."""
        if not mode or mode == "none":
            return 0

        all_groups = ["xyz", "f_dc", "f_rest", "opacity", "scaling", "rotation"]
        group_modes = {
            "adam_reset_xyz": (["xyz"], ["step", "exp_avg", "exp_avg_sq"], "zero", 0.0),
            "adam_reset_f_dc": (["f_dc"], ["step", "exp_avg", "exp_avg_sq"], "zero", 0.0),
            "adam_reset_f_rest": (["f_rest"], ["step", "exp_avg", "exp_avg_sq"], "zero", 0.0),
            "adam_reset_opacity": (["opacity"], ["step", "exp_avg", "exp_avg_sq"], "zero", 0.0),
            "adam_reset_scaling": (["scaling"], ["step", "exp_avg", "exp_avg_sq"], "zero", 0.0),
            "adam_reset_rotation": (["rotation"], ["step", "exp_avg", "exp_avg_sq"], "zero", 0.0),
            "adam_reset_step_only": (all_groups, ["step"], "zero", 0.0),
            "adam_reset_exp_avg_only": (all_groups, ["exp_avg"], "zero", 0.0),
            "adam_reset_exp_avg_sq_only": (all_groups, ["exp_avg_sq"], "zero", 0.0),
            "adam_reset_xyz_exp_avg": (["xyz"], ["exp_avg"], "zero", 0.0),
            "adam_reset_xyz_exp_avg_sq": (["xyz"], ["exp_avg_sq"], "zero", 0.0),
            "adam_reset_xyz_exp_avg_exp_avg_sq": (["xyz"], ["exp_avg", "exp_avg_sq"], "zero", 0.0),
            "adam_reset_xyz_scaling_exp_avg": (["xyz", "scaling"], ["exp_avg"], "zero", 0.0),
            "adam_reset_xyz_scaling_exp_avg_exp_avg_sq": (["xyz", "scaling"], ["exp_avg", "exp_avg_sq"], "zero", 0.0),
            "adam_decay_xyz_0p1": (["xyz"], ["exp_avg"], "decay", 0.1),
            "adam_decay_xyz_scaling_0p1": (["xyz", "scaling"], ["exp_avg"], "decay", 0.1),
        }
        if mode not in group_modes:
            raise ValueError(f"Unknown partial Adam reset mode: {mode}")

        target_groups, target_fields, action, decay = group_modes[mode]
        target_groups = set(target_groups)
        modified_fields = 0
        optimizers = [self.optimizer]
        if self.shoptimizer is not None:
            optimizers.append(self.shoptimizer)

        for opt in optimizers:
            if opt is None or not hasattr(opt, "state"):
                continue
            for group in opt.param_groups:
                if group.get("name") not in target_groups:
                    continue
                if not group.get("params"):
                    continue
                param = group["params"][0]
                state = opt.state.get(param, None)
                if not state:
                    continue
                for field in target_fields:
                    if field == "exp_avg" and self._optimizer_has_first_moment(opt, state):
                        value = self._optimizer_get_first_moment(opt, state)
                        if action == "decay":
                            value.mul_(decay)
                        else:
                            value.zero_()
                        self._optimizer_set_first_moment(opt, state, value, group)
                        modified_fields += 1
                        continue
                    if field not in state:
                        continue
                    value = state[field]
                    if field == "step":
                        if torch.is_tensor(value):
                            value.zero_()
                        else:
                            state[field] = 0
                    elif action == "decay":
                        value.mul_(decay)
                    else:
                        value.zero_()
                    modified_fields += 1

        return modified_fields

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().float().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().float().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().float().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().float().cpu().numpy()
        scale = self._scaling.detach().float().cpu().numpy()
        rotation = self._rotation.detach().float().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def reset_opacity(self):
        opacities_new = self.inverse_opacity_activation(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def reset_opacity_to(self, value):
        target = torch.full_like(self.get_opacity, value)
        opacities_new = self.inverse_opacity_activation(target)
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def load_ply(self, path):
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = self._parameter("xyz", torch.tensor(xyz, dtype=torch.float, device="cuda"))
        self._features_dc = self._parameter("features_dc", torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2))
        self._features_rest = self._features_rest_parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2))
        self._opacity = self._parameter("opacity", torch.tensor(opacities, dtype=torch.float, device="cuda"))
        self._scaling = self._parameter("scaling", torch.tensor(scales, dtype=torch.float, device="cuda"))
        self._rotation = self._parameter("rotation", torch.tensor(rots, dtype=torch.float, device="cuda"))

        self.active_sh_degree = self.max_sh_degree

    @staticmethod
    def _optimizer_has_first_moment(optimizer, state):
        if hasattr(optimizer, "has_first_moment"):
            return optimizer.has_first_moment(state)
        return "exp_avg" in state

    @staticmethod
    def _optimizer_get_first_moment(optimizer, state):
        if hasattr(optimizer, "get_first_moment"):
            return optimizer.get_first_moment(state)
        return state["exp_avg"]

    @staticmethod
    def _optimizer_set_first_moment(optimizer, state, value, group):
        if hasattr(optimizer, "set_first_moment"):
            optimizer.set_first_moment(state, value, group)
        else:
            state["exp_avg"] = value

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                parameter_name = OPTIMIZER_GROUP_TO_PARAMETER[name]
                tensor = self._parameter_tensor(parameter_name, tensor)
                stored_state = self.optimizer.state.get(group['params'][0], None)
                if stored_state is not None:
                    state_dtype = torch.float32 if hasattr(self.optimizer, "set_first_moment") else tensor.dtype
                    first_moment = torch.zeros_like(tensor, dtype=state_dtype)
                    self._optimizer_set_first_moment(self.optimizer, stored_state, first_moment, group)
                    stored_state["exp_avg_sq"] = torch.zeros_like(tensor, dtype=state_dtype)

                    del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                if stored_state is not None:
                    self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        optimizers = [self.optimizer]
        if self.shoptimizer: optimizers.append(self.shoptimizer)

        for opt in optimizers:
            for group in opt.param_groups:
                stored_state = opt.state.get(group['params'][0], None)
                if stored_state is not None:
                    first_moment = self._optimizer_get_first_moment(opt, stored_state)[mask]
                    self._optimizer_set_first_moment(opt, stored_state, first_moment, group)
                    stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                    del opt.state[group['params'][0]]
                    group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                    opt.state[group['params'][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                    optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self.xyz_gradient_accum_abs = self.xyz_gradient_accum_abs[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]
        if self.tmp_radii is not None:
            self.tmp_radii = self.tmp_radii[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        optimizers = [self.optimizer]
        if self.shoptimizer: optimizers.append(self.shoptimizer)

        for opt in optimizers:
            for group in opt.param_groups:
                assert len(group["params"]) == 1
                parameter_name = OPTIMIZER_GROUP_TO_PARAMETER[group["name"]]
                extension_tensor = self._parameter_tensor(parameter_name, tensors_dict[group["name"]])
                stored_state = opt.state.get(group['params'][0], None)
                if stored_state is not None:
                    first_moment = self._optimizer_get_first_moment(opt, stored_state)
                    state_dtype = torch.float32 if hasattr(opt, "set_first_moment") else extension_tensor.dtype
                    first_moment = torch.cat(
                        (first_moment, torch.zeros_like(extension_tensor, dtype=state_dtype)),
                        dim=0,
                    )
                    self._optimizer_set_first_moment(opt, stored_state, first_moment, group)
                    stored_state["exp_avg_sq"] = torch.cat(
                        (stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor, dtype=state_dtype)),
                        dim=0,
                    )

                    del opt.state[group['params'][0]]
                    group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                    opt.state[group['params'][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                    optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_tmp_radii):
        d = {"xyz": new_xyz,
        "f_dc": new_features_dc,
        "f_rest": new_features_rest,
        "opacity": new_opacities,
        "scaling" : new_scaling,
        "rotation" : new_rotation}

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.tmp_radii = torch.cat((self.tmp_radii, new_tmp_radii))
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.xyz_gradient_accum_abs = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")  # abs
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def densify_and_split_fastgs(self, metric_mask, filter, N=2):
        n_init_points = self.get_xyz.shape[0]

        selected_pts_mask = torch.zeros((n_init_points), dtype=bool, device="cuda")
        mask = torch.logical_and(metric_mask, filter)
        selected_pts_mask[:mask.shape[0]] = mask

        stds = self.get_scaling[selected_pts_mask].repeat(N,1)
        means =torch.zeros((stds.size(0), 3),device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._as_rasterizer_float(self._rotation)[selected_pts_mask]).repeat(N,1,1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N,1,1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N,1,1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N,1)
        new_tmp_radii = self.tmp_radii[selected_pts_mask].repeat(N)

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation, new_tmp_radii)

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone_fastgs(self, metric_mask, filter):
        selected_pts_mask = torch.logical_and(metric_mask, filter)
        
        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]
        new_tmp_radii = self.tmp_radii[selected_pts_mask]

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_tmp_radii)

    def densify_and_prune_fastgs(self, max_screen_size, min_opacity, extent, radii, args, importance_score = None, pruning_score = None):
        
        ''' 
            Densification and Pruning based on FastGS criteria:
            1.  The gaussians candidate for densification are selected based on the gradient of their position first.
            2.  Then, based on their average metric score (computed over multiple sampled views), they are either densified (cloned) or split.
                This is our main contribution compared to the vanilla 3DGS.
            3.  Finally, gaussians with low opacity or very large size are pruned.
        '''
        grad_vars = self.xyz_gradient_accum / self.denom
        grad_vars[grad_vars.isnan()] = 0.0
        self.tmp_radii = radii

        grads_abs = self.xyz_gradient_accum_abs / self.denom
        grads_abs[grads_abs.isnan()] = 0.0

        grad_qualifiers = torch.where(torch.norm(grad_vars, dim=-1) >= args.grad_thresh, True, False)
        grad_qualifiers_abs = torch.where(torch.norm(grads_abs, dim=-1) >= args.grad_abs_thresh, True, False)
        clone_qualifiers = torch.max(self.get_scaling, dim=1).values <= args.dense*extent
        split_qualifiers = torch.max(self.get_scaling, dim=1).values > args.dense*extent

        all_clones = torch.logical_and(clone_qualifiers, grad_qualifiers)
        all_splits = torch.logical_and(split_qualifiers, grad_qualifiers_abs)

        # This is our multi-view consisent metric for densification
        # We use this metric to further filter the candidates for densification, which is similar to taming 3dgs.
        metric_mask = importance_score > 5

        self.densify_and_clone_fastgs(metric_mask, all_clones)
        self.densify_and_split_fastgs(metric_mask, all_splits)

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)

        scores = 1 - pruning_score 
        to_remove = torch.sum(prune_mask)
        remove_budget = int(0.5 * to_remove)

        # The budget is not necessary for our method.
        if remove_budget:
            n_init_points = self.get_xyz.shape[0]
            padded_importance = torch.zeros((n_init_points), dtype=torch.float32)
            padded_importance[:scores.shape[0]] = 1 / (1e-6 + scores.squeeze())
            selected_pts_mask = torch.zeros_like(padded_importance, dtype=bool, device="cuda")
            sampled_indices = torch.multinomial(padded_importance, remove_budget, replacement=False)
            selected_pts_mask[sampled_indices] = True
            final_prune = torch.logical_and(prune_mask, selected_pts_mask)
            self.prune_points(final_prune)
        
        opacities_new = inverse_sigmoid(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.8))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]
        tmp_radii = self.tmp_radii
        self.tmp_radii = None

        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter,:2], dim=-1, keepdim=True)
        self.xyz_gradient_accum_abs[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter, 2:], dim=-1, keepdim=True)
        self.denom[update_filter] += 1

    def final_prune_fastgs(self, min_opacity, pruning_score = None):
        """Final-stage pruning: remove Gaussians based on opacity and multi-view consistency.
        In the final stage we remove Gaussians that have low opacity or that are flagged by
        our multi-view reconstruction consistency metric (provided as `pruning_score`)."""
        prune_mask = (self.get_opacity < min_opacity).squeeze() 
        scores_mask = pruning_score > 0.9
        final_prune = torch.logical_or(prune_mask, scores_mask)
        self.prune_points(final_prune)
