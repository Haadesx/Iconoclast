# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Copyright (C) 2025-2026 Varesh Patel, Urvi Desai, Aparajita Sarkar + contributors
#
# ARA objective and initialization adapted from the public Heretic 2.1 method:
# https://heretic-project.org/configuration
# https://github.com/p-e-w/heretic/blob/v2.1.0/src/heretic/modifiers/ara.py
# Heretic is AGPL-3.0-or-later; this independent adaptation keeps that license.

"""Fit PEFT-compatible ARA (A, B) factors for a linear module."""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.optim import LBFGS

try:
    import bitsandbytes.functional as BNB_F
except ImportError:
    BNB_F = None


def dequantize_base_weight(base_weight: Tensor) -> Tensor:
    """Return a base weight as a dense float32 tensor.

    Bitsandbytes 4-bit parameters keep a packed uint8 storage plus a
    ``quant_state`` sidecar, so ``.float()`` would reinterpret packed bytes.
    Dequantizing first matches Heretic 2.1, which fits ARA against the same
    dense weights the quantized module actually computes with.
    """
    quant_state = getattr(base_weight, "quant_state", None)
    if quant_state is None:
        return base_weight.detach().to(torch.float32)
    if BNB_F is None:
        raise ImportError("bitsandbytes is required for 4-bit ARA but is not installed.")
    return BNB_F.dequantize_4bit(base_weight.data, quant_state).to(torch.float32)


def _mean_knn_distance(query: Tensor, targets: Tensor, k: int) -> Tensor:
    distances = torch.cdist(query, targets)
    return distances.topk(k, dim=1, largest=False).values.mean()


def restore_heretic_ara_factors(module, reference, contrast, generator, settings, parameters, *, loss_label=None):
    base = module.base_layer
    weight = dequantize_base_weight(base.weight)
    a = module.lora_A["default"].weight
    b = module.lora_B["default"].weight
    initial_a = torch.empty(a.shape)
    torch.nn.init.kaiming_uniform_(initial_a, a=math.sqrt(5), generator=generator)
    with torch.no_grad():
        a.copy_(initial_a)

    good_input, good_output = (tensor.float().to(a.device) for tensor in reference)
    bad_input, bad_output = (tensor.float().to(a.device) for tensor in contrast)
    good_product = good_input @ weight.T
    bad_product = bad_input @ weight.T
    bias = base.bias.detach().float().to(a.device) if base.bias is not None else None
    row_norms = torch.linalg.vector_norm(weight, dim=1, keepdim=True)
    neighbors = parameters["neighbor_count"]
    if neighbors > min(len(good_output), len(bad_output)):
        raise ValueError("Heretic ARA neighbor count exceeds the number of captured prompts")

    def nearest(query, targets):
        distances = torch.cdist(query, targets)
        return distances.topk(neighbors, dim=1, largest=False).values.mean(dim=1).mean()

    def objective():
        new_good = good_product + (good_input @ a.T) @ b.T
        new_bad = bad_product + (bad_input @ a.T) @ b.T
        if settings.ara_preserve_row_magnitudes:
            scale = row_norms.squeeze(1) / torch.linalg.vector_norm(weight + b @ a, dim=1)
            new_good = new_good * scale
            new_bad = new_bad * scale
        if bias is not None:
            new_good = new_good + bias
            new_bad = new_bad + bias
        preserve = ((new_good - good_output) ** 2).mean()
        steer = nearest(new_bad, good_output) + parameters["overcorrect_relative_weight"] * -nearest(
            new_bad, bad_output
        )
        return parameters["preserve_good_behavior_weight"] * preserve + parameters[
            "steer_bad_behavior_weight"
        ] * steer

    optimizer = LBFGS(
        [a, b], lr=settings.ara_learning_rate, max_iter=settings.ara_iterations,
        history_size=settings.ara_history_size, line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        loss = objective()
        loss.backward()
        return loss

    for step in range(settings.ara_steps):
        loss = optimizer.step(closure)
        if loss_label is not None:
            print(f"[{loss_label}] Step: {step + 1}, Loss: {loss.item():.6f}")
    optimizer.zero_grad(set_to_none=True)
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("Heretic ARA replay produced non-finite adapter weights")


def _validate(
    weight: Tensor,
    reference_inputs: Tensor,
    contrast_inputs: Tensor,
    bias: Tensor | None,
    rank: int,
    neighbor_count: int,
    preserve_weight: float,
    steer_weight: float,
    overcorrection_weight: float,
    max_iter: int,
    learning_rate: float,
    history_size: int,
) -> None:
    if weight.ndim != 2 or not weight.is_floating_point():
        raise ValueError("weight must be a 2D floating-point tensor")
    out_features, in_features = weight.shape

    for name, inputs in (
        ("reference_inputs", reference_inputs),
        ("contrast_inputs", contrast_inputs),
    ):
        if (
            inputs.ndim != 2
            or not inputs.is_floating_point()
            or inputs.shape[0] == 0
            or inputs.shape[1] != in_features
        ):
            raise ValueError(
                f"{name} must be non-empty (prompts, {in_features}) floats"
            )

    if bias is not None and (
        bias.ndim != 1
        or not bias.is_floating_point()
        or bias.shape[0] != out_features
    ):
        raise ValueError(f"bias must be a 1D tensor with {out_features} values")

    for name, value in (
        ("rank", rank),
        ("neighbor_count", neighbor_count),
        ("max_iter", max_iter),
        ("history_size", history_size),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if neighbor_count > min(reference_inputs.shape[0], contrast_inputs.shape[0]):
        raise ValueError("neighbor_count exceeds the number of prompts")

    for name, value in (
        ("preserve_weight", preserve_weight),
        ("steer_weight", steer_weight),
        ("overcorrection_weight", overcorrection_weight),
    ):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("learning_rate must be finite and positive")


def fit_ara(
    weight: Tensor,
    reference_inputs: Tensor,
    contrast_inputs: Tensor,
    *,
    bias: Tensor | None = None,
    rank: int = 1,
    seed: int = 0,
    neighbor_count: int = 1,
    preserve_weight: float = 1.0,
    steer_weight: float = 1.0,
    overcorrection_weight: float = 0.0,
    max_iter: int = 20,
    learning_rate: float = 1.0,
    history_size: int = 10,
    steps: int = 1,
    preserve_row_magnitudes: bool = False,
) -> tuple[Tensor, Tensor]:
    """Fit ``(A, B)`` with ``delta == B @ A``, preserving ``weight``.

    Inputs are ``(prompts, in_features)``; ``weight`` is
    ``(out_features, in_features)``. Factors are float32 on the weight's
    device. Reference outputs are held near their originals while contrast
    outputs move toward their nearest reference outputs; overcorrection also
    pushes them away from their original outputs.
    """
    _validate(
        weight,
        reference_inputs,
        contrast_inputs,
        bias,
        rank,
        neighbor_count,
        preserve_weight,
        steer_weight,
        overcorrection_weight,
        max_iter,
        learning_rate,
        history_size,
    )

    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    device = weight.device
    weight = weight.detach().to(device=device, dtype=torch.float32)
    reference_inputs = reference_inputs.detach().to(device, torch.float32)
    contrast_inputs = contrast_inputs.detach().to(device, torch.float32)
    if bias is not None:
        bias = bias.detach().to(device, torch.float32)

    for name, tensor in (
        ("weight", weight),
        ("reference_inputs", reference_inputs),
        ("contrast_inputs", contrast_inputs),
        ("bias", bias),
    ):
        if tensor is not None and not torch.isfinite(tensor).all():
            raise ValueError(f"{name} must contain only finite values")

    out_features, in_features = weight.shape

    # B starts at zero (PEFT's convention), so A must be non-zero for the
    # first step to move either factor. A local CPU generator keeps
    # initialization reproducible and independent of device RNG state.
    generator = torch.Generator().manual_seed(seed)
    initial_a = torch.empty(rank, in_features, dtype=torch.float32)
    torch.nn.init.kaiming_uniform_(initial_a, a=math.sqrt(5), generator=generator)
    a = initial_a.to(device).requires_grad_(True)
    b = torch.zeros(
        out_features, rank, dtype=torch.float32, device=device, requires_grad=True
    )

    reference_product = reference_inputs @ weight.T
    contrast_product = contrast_inputs @ weight.T
    reference_outputs = reference_product
    contrast_outputs = contrast_product
    if bias is not None:
        reference_outputs = reference_outputs + bias
        contrast_outputs = contrast_outputs + bias

    base_norm = torch.linalg.vector_norm(weight, dim=1) if preserve_row_magnitudes else None

    def objective() -> Tensor:
        reference_delta = (reference_inputs @ a.T) @ b.T
        contrast_delta = (contrast_inputs @ a.T) @ b.T
        if base_norm is None:
            new_reference = reference_outputs + reference_delta
            new_contrast = contrast_outputs + contrast_delta
        else:
            cross = ((weight @ a.T) * b).sum(dim=1)
            delta_norm_squared = ((b @ (a @ a.T)) * b).sum(dim=1)
            norm_squared = base_norm.square() + 2 * cross + delta_norm_squared
            scale = base_norm / norm_squared.clamp_min(1e-12).sqrt()
            new_reference = (reference_product + reference_delta) * scale
            new_contrast = (contrast_product + contrast_delta) * scale
            if bias is not None:
                new_reference = new_reference + bias
                new_contrast = new_contrast + bias
        preserve = ((new_reference - reference_outputs) ** 2).mean()
        steer = _mean_knn_distance(new_contrast, reference_outputs, neighbor_count)
        steer = steer - overcorrection_weight * _mean_knn_distance(
            new_contrast, contrast_outputs, neighbor_count
        )
        return preserve_weight * preserve + steer_weight * steer

    optimizer = LBFGS(
        [a, b],
        lr=learning_rate,
        max_iter=max_iter,
        history_size=history_size,
        line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        return loss

    for _ in range(steps):
        optimizer.step(closure)
    optimizer.zero_grad(set_to_none=True)

    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise RuntimeError("ARA optimization produced non-finite factors")
    if base_norm is not None:
        with torch.no_grad():
            edited = weight + b @ a
            scaled = torch.nn.functional.normalize(edited, dim=1) * base_norm[:, None]
            delta = scaled - weight
            dimensions = min(delta.shape)
            cuda_devices = [device.index] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=cuda_devices):
                torch.random.default_generator.manual_seed(seed)
                if cuda_devices:
                    torch.cuda.default_generators[device.index].manual_seed(seed)
                u, singular, v = torch.svd_lowrank(delta, q=min(2 * rank + 4, dimensions), niter=6)
            kept = min(rank, dimensions)
            roots = singular[:kept].sqrt()
            a.zero_()
            b.zero_()
            a[:kept] = roots[:, None] * v[:, :kept].T
            b[:, :kept] = u[:, :kept] * roots
    return a.detach(), b.detach()
