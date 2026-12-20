import math

import torch
from torch.optim import Optimizer


def _quantize_blockwise(value, block_size):
    flat = value.detach().reshape(-1).float()
    block_count = (flat.numel() + block_size - 1) // block_size
    padded_count = block_count * block_size
    if padded_count != flat.numel():
        padded = torch.zeros(padded_count, dtype=torch.float32, device=flat.device)
        padded[:flat.numel()].copy_(flat)
        flat = padded

    blocks = flat.reshape(block_count, block_size)
    scales = blocks.abs().max(dim=1).values.div_(127.0)
    scales = torch.where(scales == 0, torch.ones_like(scales), scales)
    quantized = torch.round(blocks / scales[:, None]).clamp_(-127, 127)
    quantized = quantized.reshape(-1)[:value.numel()].reshape_as(value).to(torch.int8)
    return quantized, scales


def _dequantize_blockwise(quantized, scales, block_size):
    expanded_scales = scales[:, None].expand(-1, block_size).reshape(-1)
    expanded_scales = expanded_scales[:quantized.numel()]
    return (quantized.reshape(-1).float() * expanded_scales).reshape_as(quantized)


class QuantizedFirstMomentAdam(Optimizer):
    """Adam with optional block-wise INT8 first moments and FP32 second moments.

    Parameters and gradients must remain FP32. Parameter groups opt in with
    ``quantize_first_moment=True``. The implementation is intentionally
    unfused: its purpose is to measure persistent optimizer-state memory and
    convergence before considering a fused implementation.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, block_size=2048):
        if lr < 0.0:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if eps < 0.0:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError("Invalid beta parameters: {}".format(betas))
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        defaults = dict(lr=lr, betas=betas, eps=eps, block_size=int(block_size))
        super().__init__(params, defaults)

        for group in self.param_groups:
            group.setdefault("quantize_first_moment", False)
            group.setdefault("block_size", int(block_size))
            for param in group["params"]:
                if param.dtype != torch.float32:
                    raise ValueError(
                        "QuantizedFirstMomentAdam requires FP32 parameters; "
                        "group {} has {}".format(group.get("name", "unnamed"), param.dtype)
                    )

    @staticmethod
    def has_first_moment(state):
        return "exp_avg" in state or "exp_avg_q" in state

    @staticmethod
    def get_first_moment(state):
        if "exp_avg_q" in state:
            return _dequantize_blockwise(
                state["exp_avg_q"],
                state["exp_avg_scale"],
                int(state["first_moment_block_size"]),
            )
        return state["exp_avg"]

    @staticmethod
    def set_first_moment(state, value, group=None):
        quantized = state.get("first_moment_quantized", False)
        block_size = state.get("first_moment_block_size", None)
        if group is not None:
            quantized = bool(group.get("quantize_first_moment", quantized))
            block_size = int(group.get("block_size", block_size or 2048))

        state["first_moment_quantized"] = bool(quantized)
        state["first_moment_block_size"] = int(block_size or 2048)
        if quantized:
            quantized_value, scales = _quantize_blockwise(
                value,
                state["first_moment_block_size"],
            )
            state["exp_avg_q"] = quantized_value
            state["exp_avg_scale"] = scales
            state.pop("exp_avg", None)
        else:
            state["exp_avg"] = value.float()
            state.pop("exp_avg_q", None)
            state.pop("exp_avg_scale", None)

    def _initialize_state(self, param, group):
        state = self.state[param]
        state["step"] = 0
        state["exp_avg_sq"] = torch.zeros_like(param, dtype=torch.float32)
        state["first_moment_quantized"] = bool(group["quantize_first_moment"])
        state["first_moment_block_size"] = int(group["block_size"])
        self.set_first_moment(state, torch.zeros_like(param, dtype=torch.float32), group)
        return state

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.grad.is_sparse:
                    raise RuntimeError("QuantizedFirstMomentAdam does not support sparse gradients")
                if param.dtype != torch.float32:
                    raise RuntimeError("QuantizedFirstMomentAdam parameters must stay FP32")

                state = self.state[param]
                if len(state) == 0:
                    state = self._initialize_state(param, group)

                state["step"] += 1
                exp_avg = self.get_first_moment(state)
                exp_avg_sq = state["exp_avg_sq"]
                grad = param.grad.float()

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bias_correction1 = 1.0 - beta1 ** state["step"]
                bias_correction2 = 1.0 - beta2 ** state["step"]
                step_size = group["lr"] / bias_correction1
                denominator = exp_avg_sq.sqrt().div_(math.sqrt(bias_correction2))
                denominator.add_(group["eps"])
                param.addcdiv_(exp_avg, denominator, value=-step_size)

                self.set_first_moment(state, exp_avg, group)

        return loss

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # PyTorch 1.12 casts all tensor states to the parameter dtype. Restore
        # the integer storage and explicit FP32 scale after loading.
        for group in self.param_groups:
            for param in group["params"]:
                state = self.state.get(param, None)
                if not state:
                    continue
                state["exp_avg_sq"] = state["exp_avg_sq"].float()
                if state.get("first_moment_quantized", False):
                    state["exp_avg_q"] = state["exp_avg_q"].round().clamp_(-127, 127).to(torch.int8)
                    state["exp_avg_scale"] = state["exp_avg_scale"].float()
                elif "exp_avg" in state:
                    state["exp_avg"] = state["exp_avg"].float()
