#!/usr/bin/env python3
"""Verify all 12 sparse optimizers through their real Ascend C C ABI.

The oracle is independent NumPy, derived from golden/trainer/optimizer/cuda/
impl/*/*.h and common/cuda_optimizer/cuda_optimizer.h, not a CPU replacement
for the implementation under test. Configs mirror standalone_config.h only;
they are explicitly NOT the external Erdos ABI. No CUDA/NPU code is imported
by the oracle. torch_npu is loaded only when constructing the device runner.

Usage: python3 src/tests/verify_sparse.py --library src/build/sparse.so \
           --device 0 --report /path/on/data/disk/sparse_verification.json

Finite values use rtol=1e-5, atol=1e-6. Flags, shared counts/steps, untouched
buffers, rejected writes, and copied get results are checked bit-for-bit.
Every finite shape case calls the three named exports for its algorithm;
branch cases exercise the generic dispatch API as well.
Use --algorithm ftrl --case finite_dim_1 for a focused fresh-process rerun.
After a device-context fault, the remaining selected cases are recorded as
not_run, grouped under that first fault; no additional kernels are launched.
"""

import argparse
import ctypes
import fnmatch
import hashlib
import json
import sys
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np


F = np.float32
RTOL, ATOL = 1e-5, 1e-6
REPO = Path(__file__).resolve().parents[2]
ORACLE_TYPE = "independent NumPy translation of golden CUDA FP32 functors; RMSPropV2 FP64 intermediates"


class AdaCountConfig(ctypes.Structure):
    _fields_ = [("init_state_value", ctypes.c_float),
                ("clip_state_value", ctypes.c_float),
                ("weight_decay", ctypes.c_float),
                ("ignore_zero_grad", ctypes.c_bool),
                ("nan_log_interval", ctypes.c_int)]


class AdaGradConfig(ctypes.Structure):
    _fields_ = AdaCountConfig._fields_


class AdaNormConfig(ctypes.Structure):
    _fields_ = AdaCountConfig._fields_ + [
        ("norm_reduce_size", ctypes.c_size_t),
        ("weight_dim", ctypes.c_size_t), ("max_reduce", ctypes.c_bool)]


class AdamWConfig(ctypes.Structure):
    _fields_ = [("weight_decay", ctypes.c_float), ("beta1", ctypes.c_float),
                ("beta2", ctypes.c_float), ("epsilon", ctypes.c_float),
                ("nan_log_interval", ctypes.c_int)]


class AssignConfig(ctypes.Structure):
    # Empty C++ classes occupy one byte; an empty ctypes.Structure occupies zero.
    _fields_ = [("_reserved", ctypes.c_uint8)]


class FTRLConfig(ctypes.Structure):
    _fields_ = [("clip_state_value", ctypes.c_float),
                ("const_bias", ctypes.c_float), ("lambda1", ctypes.c_float),
                ("lambda2", ctypes.c_float), ("epsilon", ctypes.c_float),
                ("nan_log_interval", ctypes.c_int)]


class AdaCountGroupLassoConfig(ctypes.Structure):
    _fields_ = [("weight_dim", ctypes.c_size_t), ("lambda1", ctypes.c_float),
                ("lambda2", ctypes.c_float), ("epsilon", ctypes.c_float),
                ("is_group_normalize", ctypes.c_bool),
                ("nan_log_interval", ctypes.c_int)]


class FTRLGroupLassoConfig(ctypes.Structure):
    _fields_ = AdaCountGroupLassoConfig._fields_


class MovingAverageConfig(ctypes.Structure):
    _fields_ = [("momentum", ctypes.c_float),
                ("fid_cnt_normalization", ctypes.c_bool)]


class RMSPropV2Config(ctypes.Structure):
    _fields_ = [("beta2", ctypes.c_float), ("weight_decay", ctypes.c_float),
                ("epsilon", ctypes.c_float),
                ("ignore_zero_grad", ctypes.c_bool),
                ("nan_log_interval", ctypes.c_int)]


class SGDConfig(ctypes.Structure):
    _fields_ = [("weight_decay", ctypes.c_float),
                ("nan_log_interval", ctypes.c_int)]


@dataclass(frozen=True)
class Algorithm:
    kind: int
    name: str
    config_type: type
    state_count: int
    shared_state0: bool = False
    shared_state2: bool = False

    def symbol(self, api):
        return f"helios_sparse_{self.name}_{api}_f32"


ALGORITHMS = (
    Algorithm(0, "adacount", AdaCountConfig, 1, True),
    Algorithm(1, "adacount_group_lasso", AdaCountGroupLassoConfig, 2, True),
    Algorithm(2, "adagrad", AdaGradConfig, 1),
    Algorithm(3, "adamw", AdamWConfig, 3, False, True),
    Algorithm(4, "adanorm", AdaNormConfig, 1, True),
    Algorithm(5, "assign", AssignConfig, 0),
    Algorithm(6, "ftrl", FTRLConfig, 2),
    Algorithm(7, "ftrl_group_lasso", FTRLGroupLassoConfig, 2),
    Algorithm(8, "ftrl_vec", FTRLConfig, 2),
    Algorithm(9, "moving_average", MovingAverageConfig, 0),
    Algorithm(10, "rmsprop_v2", RMSPropV2Config, 1),
    Algorithm(11, "sgd", SGDConfig, 0),
)
RECOVER_KINDS = {1, 6, 7, 8}
GROUP_KINDS = {1, 7}


def config_for(algorithm, dim, overrides=None):
    defaults = dict(init_state_value=F(1.5), clip_state_value=F(0),
                    weight_decay=F(0.12), ignore_zero_grad=False,
                    nan_log_interval=1, norm_reduce_size=min(5, dim),
                    weight_dim=dim, max_reduce=False, beta1=F(0.8),
                    beta2=F(0.7), epsilon=F(0.03), const_bias=F(0.04),
                    lambda1=F(0.08), lambda2=F(0.12),
                    is_group_normalize=False, momentum=F(0.65),
                    fid_cnt_normalization=False, _reserved=0)
    defaults.update(overrides or {})
    config = algorithm.config_type()
    for name, dtype in config._fields_:
        setattr(config, name, defaults[name].item()
                if isinstance(defaults[name], np.generic) else defaults[name])
    return config


def config_values(config):
    result = {}
    for name, dtype in config._fields_:
        value = getattr(config, name)
        result[name] = F(value) if dtype is ctypes.c_float else value
    return result


def state_shapes(algorithm, rows, dim):
    return [(rows, 1 if (i == 0 and algorithm.shared_state0) or
             (i == 2 and algorithm.shared_state2) else dim)
            for i in range(algorithm.state_count)]


def block_sum(values):
    """CUDA cuda_utils.cuh warp tree, then sequential sum of warp lane zero.

    The standalone launcher pads its block to a power of two >=32. Inactive
    columns contribute zero; this also gives defined odd-width reductions.
    """
    values = np.asarray(values, dtype=np.float32)
    width = max(32, 1 << (len(values) - 1).bit_length())
    lanes = np.zeros(width, dtype=np.float32)
    lanes[:len(values)] = values
    warp_sums = []
    for offset in range(0, width, 32):
        warp = lanes[offset:offset + 32].copy()
        for shift in (16, 8, 4, 2, 1):
            old = warp.copy()
            warp[:32 - shift] = F(old[:32 - shift] + old[shift:])
        warp_sums.append(warp[0])
    result = F(0)
    for value in warp_sums:
        result = F(result + value)
    return result


def group_factor(c, z, iszero):
    if iszero:
        return F(1)
    norm = F(abs(F(np.sqrt(block_sum(F(z * z))))))
    threshold = c["lambda1"]
    if c["is_group_normalize"]:
        threshold = F(threshold * F(np.sqrt(F(c["weight_dim"]))))
    if norm <= threshold:
        return F(1)
    return F(F(threshold - norm) / norm)


def group_weight(c, n, z, iszero, factor, reset, lr, failed=False):
    if iszero:
        return z, failed
    result = F(0)
    if factor < 0:
        denominator = F(F(F(c["epsilon"] + F(np.sqrt(n))) / lr) + c["lambda2"])
        result = F(F(z * factor) / denominator)
    if not failed and np.isfinite(result) and np.isfinite(factor):
        return result, False
    return reset, True


def ftrl_weight(c, n, z, lr):
    result = c["const_bias"]
    if abs(z) > c["lambda1"]:
        sign = F(int(z > 0) - int(z < 0))
        numerator = F(-F(z - F(sign * c["lambda1"])))
        denominator = F(F(F(c["epsilon"] + F(np.sqrt(n))) / lr) + c["lambda2"])
        result = F(numerator / denominator)
    return result if np.isfinite(result) else c["const_bias"]


class Oracle:
    def __init__(self, algorithm, config, weights, rows, dim):
        self.algorithm = algorithm
        self.c = config_values(config)
        self.rows, self.dim = rows, dim
        self.weights = None if weights is None else weights.copy()
        self.states = [np.full(shape, F(-314), dtype=np.float32)
                       for shape in state_shapes(algorithm, rows, dim)]
        self.flags = np.zeros(rows, dtype=np.int32)
        self.written = {}

    def mark_write(self, name, row, column):
        self.written[name][row, column] = True

    def init(self):
        kind, c = self.algorithm.kind, self.c
        for state in self.states:
            state.fill(0)
        if kind in (0, 2, 4):
            self.states[0].fill(c["init_state_value"])
        if kind in GROUP_KINDS and self.weights is not None:
            self.states[1][:] = self.weights

    def get(self, lr):
        if self.weights is not None:
            return self.weights.copy()
        kind = self.algorithm.kind
        result = np.zeros((self.rows, self.dim), dtype=np.float32)
        with np.errstate(all="ignore"):
            for row in range(self.rows):
                n, z = self.states[0][row], self.states[1][row]
                if kind in (6, 8):
                    for i in range(self.dim):
                        result[row, i] = ftrl_weight(self.c, n[i], z[i], F(lr))
                elif kind in GROUP_KINDS:
                    zero = n[0] == 0 if kind == 1 else block_sum(n) == 0
                    factor = group_factor(self.c, z, zero)
                    for i in range(self.dim):
                        result[row, i], failed = group_weight(
                            self.c, n[0] if kind == 1 else n[i], z[i],
                            zero, factor, F(0), F(lr))
                        # The standalone get ABI exposes the functor's local
                        # diagnostic through its optional atomic row flag.
                        self.flags[row] |= int(failed)
                else:
                    raise ValueError("weight recovery is only defined for FTRL/group variants")
        return result

    def update(self, grads, lr, batchsize, current_step, update_by_avg,
               queue_count, queue_counts, ignore_zero_rows):
        result_grads = grads.copy()
        self.written = {f"state{i}": np.zeros_like(state, dtype=bool)
                        for i, state in enumerate(self.states)}
        self.written["grads"] = np.zeros_like(grads, dtype=bool)
        if self.weights is not None:
            self.written["weights"] = np.zeros_like(self.weights, dtype=bool)
        with np.errstate(all="ignore"):
            for row in range(self.rows):
                for queue in range(max(1, queue_count)):
                    grad = result_grads[row, queue] if queue_count else result_grads[row]
                    # CUDA filters zero rows before averaging each mini batch.
                    if ignore_zero_rows and np.all(grad == 0):
                        continue
                    batch = int(queue_counts[row, queue]) if queue_count else batchsize
                    if update_by_avg:
                        grad[:] = F(grad / F(batch))
                        if queue_count:
                            self.written["grads"][row, queue] = True
                        else:
                            self.written["grads"][row] = True
                    failures = self.update_row(row, grad, F(lr), batch, current_step)
                    self.flags[row] |= int(np.any(failures))
        return result_grads

    def update_row(self, row, grad, lr, batch, step):
        kind, c = self.algorithm.kind, self.c
        w = None if self.weights is None else self.weights[row]
        states = [state[row] for state in self.states]
        failed = np.zeros(self.dim, dtype=bool)
        if kind in GROUP_KINDS:
            return self.update_group(row, kind, c, w, states, grad, lr, batch)
        if kind in (0, 4):
            old_n = states[0][0]
            n = c["init_state_value"] if old_n < 0 else old_n
            if kind == 0:
                new_n = F(n + F(batch))
            else:
                reduced = F(0)
                for j in range(c["norm_reduce_size"]):
                    g = grad[(step + j) % c["weight_dim"]]
                    square = F(g * g)
                    # std::max(a,b) retains a when b is NaN.
                    reduced = square if c["max_reduce"] and reduced < square else (
                        reduced if c["max_reduce"] else F(reduced + square))
                if not c["max_reduce"]:
                    reduced = F(reduced / F(c["norm_reduce_size"]))
                new_n = F(reduced + n)
            if c["clip_state_value"] > 0 and new_n > c["clip_state_value"]:
                new_n = c["clip_state_value"]
            eta = F(lr / F(np.sqrt(new_n)))
            for i in range(self.dim):
                decay = F(0) if grad[i] == 0 and c["ignore_zero_grad"] else c["weight_decay"]
                dx = F(grad[i] + F(decay * w[i]))
                candidate = F(w[i] - F(eta * dx))
                if np.isfinite(candidate):
                    w[i] = candidate
                    self.mark_write("weights", row, i)
                else:
                    failed[i] = True
            # thread 0's local nan flag controls shared n, not a row OR.
            if not failed[0]:
                states[0][0] = new_n
                self.mark_write("state0", row, 0)
            return failed
        adam_step = None
        if kind == 3:
            adam_step = F(states[2][0] + F(1))
            if np.isinf(adam_step):
                adam_step = F(np.finfo(np.float32).max)
        for i in range(self.dim):
            g = grad[i]
            if kind == 2:
                n = states[0][i]
                if n < 0:
                    # Original source writes the reset but still computes
                    # this candidate from its pre-reset local `state`.
                    states[0][i] = c["init_state_value"]
                    self.mark_write("state0", row, i)
                decay = F(0) if g == 0 and c["ignore_zero_grad"] else c["weight_decay"]
                dx = F(g + F(decay * w[i]))
                new_n = F(n + F(dx * dx))
                if c["clip_state_value"] > 0 and new_n > c["clip_state_value"]:
                    new_n = c["clip_state_value"]
                eta = F(lr * F(F(1) / F(np.sqrt(new_n))))
                candidate = F(w[i] - F(eta * dx))
                if new_n > 0 and np.isfinite(candidate) and np.isfinite(new_n):
                    w[i], states[0][i] = candidate, new_n
                    self.mark_write("weights", row, i)
                    self.mark_write("state0", row, i)
                else:
                    failed[i] = True
            elif kind == 3:
                m, v = states[0][i], states[1][i]
                candidate = F(w[i] * F(F(1) - F(lr * c["weight_decay"])))
                new_m = F(m + F(F(F(1) - c["beta1"]) * F(g - m)))
                new_v = F(v * c["beta2"])
                new_v = F(new_v + F(F(F(F(1) - c["beta2"]) * g) * g))
                correction1 = F(F(1) - F(np.power(c["beta1"], adam_step)))
                correction2 = F(F(1) - F(np.power(c["beta2"], adam_step)))
                step_size = F(lr / correction1)
                denominator = F(F(F(np.sqrt(new_v)) /
                                  F(np.power(correction2, F(0.5)))) + c["epsilon"])
                candidate = F(candidate - F(F(step_size * new_m) / denominator))
                if not (np.isnan(new_m) or np.isnan(new_v) or np.isnan(candidate)):
                    w[i], states[0][i], states[1][i] = candidate, new_m, new_v
                    for name in ("weights", "state0", "state1"):
                        self.mark_write(name, row, i)
                    if i == 0:
                        states[2][0] = adam_step
                        self.mark_write("state2", row, 0)
                else:
                    failed[i] = True
            elif kind == 5:
                if np.isfinite(g):
                    w[i] = g
                    self.mark_write("weights", row, i)
                else:
                    failed[i] = True
            elif kind in (6, 8):
                n, z = states[0][i], states[1][i]
                old_w = ftrl_weight(c, n, z, lr) if w is None else w[i]
                new_n = F(n + F(g * g))
                sigma = F(F(F(np.sqrt(new_n)) - F(np.sqrt(n))) / lr)
                new_z = F(F(z + g) - F(sigma * old_w))
                if c["clip_state_value"] > 0 and new_n > c["clip_state_value"]:
                    new_n = c["clip_state_value"]
                # The source writes stored w before checking new states.
                if w is not None:
                    w[i] = ftrl_weight(c, new_n, new_z, lr)
                    self.mark_write("weights", row, i)
                if new_n >= 0 and np.isfinite(new_n) and np.isfinite(new_z):
                    states[0][i], states[1][i] = new_n, new_z
                    self.mark_write("state0", row, i)
                    self.mark_write("state1", row, i)
                else:
                    failed[i] = True
            elif kind == 9:
                candidate = F(c["momentum"] * w[i])
                if not c["fid_cnt_normalization"]:
                    candidate = F(candidate + F(F(F(1) - c["momentum"]) * g))
                if not np.isnan(candidate):
                    w[i] = candidate
                    self.mark_write("weights", row, i)
                else:
                    failed[i] = True
            elif kind == 10:
                decay = F(0) if g == 0 and c["ignore_zero_grad"] else c["weight_decay"]
                beta = F(1) if g == 0 and c["ignore_zero_grad"] else c["beta2"]
                dx = np.float64(g) + np.float64(decay) * np.float64(w[i])
                new_v = F(np.float64(beta) * np.float64(states[0][i]) + dx * dx)
                # sqrt(v)+epsilon is FP32, whereas eta and dx are FP64.
                denominator = F(F(np.sqrt(new_v)) + c["epsilon"])
                eta = np.float64(lr) / np.float64(denominator)
                candidate = F(np.float64(w[i]) - eta * dx)
                if np.isfinite(new_v) and np.isfinite(candidate) and new_v >= 0:
                    states[0][i], w[i] = new_v, candidate
                    self.mark_write("state0", row, i)
                    self.mark_write("weights", row, i)
                else:
                    failed[i] = True
            elif kind == 11:
                dx = F(g + F(c["weight_decay"] * w[i]))
                candidate = F(w[i] - F(lr * dx))
                if np.isfinite(candidate):
                    w[i] = candidate
                    self.mark_write("weights", row, i)
                else:
                    failed[i] = True
            else:
                raise ValueError(f"unknown optimizer kind {kind}")
        return failed

    def update_group(self, row, kind, c, w, states, grad, lr, batch):
        n, z = states
        old_n, old_z = n.copy(), z.copy()
        old_w = None if w is None else w.copy()
        failed = np.zeros(self.dim, dtype=bool)
        # With stored weights the source leaves iszero_n false (FTRLGL).
        iszero = (old_n[0] == 0 if kind == 1 else block_sum(old_n) == 0) if w is None else False
        factor = group_factor(c, old_z, iszero) if w is None else None
        recovered = np.empty(self.dim, dtype=np.float32)
        for i in range(self.dim):
            if w is None:
                recovered[i], failed[i] = group_weight(
                    c, old_n[0] if kind == 1 else old_n[i], old_z[i],
                    iszero, factor, F(0), lr)
            else:
                recovered[i] = old_w[i]
            ni = old_n[0] if kind == 1 else old_n[i]
            zi = F(0) if (ni == 0 if kind == 1 else iszero) else old_z[i]
            new_n = F(ni + F(batch)) if kind == 1 else F(ni + F(grad[i] * grad[i]))
            sigma = F(F(F(np.sqrt(new_n)) - F(np.sqrt(ni))) / lr)
            new_z = F(F(zi + grad[i]) - F(sigma * recovered[i]))
            if np.isfinite(new_n) and np.isfinite(new_z):
                z[i] = new_z
                self.mark_write("state1", row, i)
                if kind == 7:
                    n[i] = new_n
                    self.mark_write("state0", row, i)
            else:
                failed[i] = True
        if kind == 1 and not failed[0]:
            n[0] = F((F(0) if old_n[0] < 0 else old_n[0]) + F(batch))
            self.mark_write("state0", row, 0)
        if w is not None:
            factor = group_factor(c, z, False)
            for i in range(self.dim):
                w[i], failed[i] = group_weight(
                    c, n[0] if kind == 1 else n[i], z[i], False,
                    factor, old_w[i], lr, failed[i])
                if not failed[i]:
                    self.mark_write("weights", row, i)
        return failed


@dataclass
class Case:
    algorithm: Algorithm
    name: str
    rows: int = 3
    dim: int = 7
    steps: int = 3
    named: bool = False
    stored_weights: bool = True
    lr: float = 0.05
    batchsize: int = 4
    current_step: int = 0
    update_by_avg: bool = False
    queue_count: int = 0
    ignore_zero_rows: bool = False
    config_overrides: dict = field(default_factory=dict)
    pattern: str = "finite"
    state_pattern: str = "init"

    def inputs(self):
        rng = np.random.default_rng(20261218 + self.algorithm.kind * 100 + self.dim)
        weights = rng.uniform(-0.8, 0.8, (self.rows, self.dim)).astype(np.float32)
        shape = (self.rows, self.queue_count, self.dim) if self.queue_count else weights.shape
        grads = rng.uniform(-0.7, 0.7, shape).astype(np.float32)
        counts = np.tile(np.arange(1, self.queue_count + 1, dtype=np.int32) + 1,
                         (self.rows, 1)) if self.queue_count else None
        flat = grads.reshape(self.rows, max(1, self.queue_count), self.dim)
        if self.pattern == "zeros":
            grads.fill(0)
        elif self.pattern == "mixed_zeros":
            flat[:, :, ::2] = 0
        elif self.pattern == "zero_rows":
            flat[0] = 0
            if self.queue_count > 1:
                flat[1, 0] = 0
        elif self.pattern == "nan_first":
            flat[0, 0, 0] = np.nan
            flat[1, 0, min(1, self.dim - 1)] = np.inf
            flat[2, 0, -1] = -np.inf
        elif self.pattern == "nan_middle_tail":
            flat[0, 0, self.dim // 2] = np.nan
            flat[1, 0, -1] = np.inf
            flat[2, 0, -1] = -np.inf
        elif self.pattern == "nan_payload":
            # Rejected writes preserve both NaN payloads and signed zero.
            bits = np.array([0x7FC12345, 0x80000000, 0, 0xFFC54321], dtype=np.uint32)
            weights.flat[:min(4, weights.size)] = bits.view(np.float32)[:min(4, weights.size)]
            grads.fill(np.nan)
        elif self.pattern == "queue_nan":
            flat[0, 0, 0] = np.nan
            flat[1, 1, self.dim // 2] = np.nan
            flat[2, 2, -1] = np.inf
        return weights if self.stored_weights else None, grads, counts


def cases():
    for algorithm in ALGORITHMS:
        for dim in (1, 7, 33, 65):
            yield Case(algorithm, f"finite_dim_{dim}", dim=dim, named=True)
        for pattern in ("zeros", "mixed_zeros", "nan_first", "nan_middle_tail", "nan_payload"):
            yield Case(algorithm, pattern, pattern=pattern)
        yield Case(algorithm, "avg_sum", update_by_avg=True)
        yield Case(algorithm, "mini_batch_sequential", queue_count=3)
        yield Case(algorithm, "mini_batch_avg", queue_count=3, update_by_avg=True)
        yield Case(algorithm, "mini_batch_nan_local", queue_count=3, pattern="queue_nan")
        yield Case(algorithm, "ignore_zero_rows_sum", pattern="zero_rows", ignore_zero_rows=True)
        yield Case(algorithm, "ignore_zero_rows_mini_avg", queue_count=3,
                   update_by_avg=True, ignore_zero_rows=True, pattern="zero_rows")
        if algorithm.kind in (0, 2, 4, 10):
            yield Case(algorithm, "ignore_zero_grad", pattern="mixed_zeros",
                       config_overrides={"ignore_zero_grad": True})
            yield Case(algorithm, "negative_state", state_pattern="negative")
        if algorithm.kind in (0, 2, 4, 6, 8):
            yield Case(algorithm, "state_clip", config_overrides={"clip_state_value": 1.6})
        if algorithm.kind == 4:
            yield Case(algorithm, "norm_max_wrap", current_step=5,
                       config_overrides={"max_reduce": True, "norm_reduce_size": 7})
            yield Case(algorithm, "norm_max_nan", current_step=0, pattern="nan_first",
                       config_overrides={"max_reduce": True, "norm_reduce_size": 7})
        if algorithm.kind == 3:
            yield Case(algorithm, "shared_step_first_reject", pattern="nan_first")
        if algorithm.kind in GROUP_KINDS:
            yield Case(algorithm, "group_normalize", dim=33,
                       config_overrides={"is_group_normalize": True})
            yield Case(algorithm, "group_threshold_zero", config_overrides={"lambda1": 100.0})
        if algorithm.kind in RECOVER_KINDS:
            yield Case(algorithm, "state_recovery_get_update", stored_weights=False)
            yield Case(algorithm, "state_recovery_nan", stored_weights=False,
                       state_pattern="nonfinite")
        if algorithm.kind == 9:
            yield Case(algorithm, "fid_normalization_source_branch",
                       config_overrides={"fid_cnt_normalization": True})


class GuardedTensor:
    def __init__(self, torch, array, device, integer=False):
        self.integer = integer
        self.sentinel = -777 if integer else F(12345)
        dtype = torch.int32 if integer else torch.float32
        self.storage = torch.full((array.size + 2,), float(self.sentinel) if not integer
                                  else self.sentinel, dtype=dtype, device=device)
        self.tensor = self.storage[1:-1].view(array.shape)
        self.tensor.copy_(torch.from_numpy(array.copy()))

    def numpy(self):
        return self.tensor.cpu().numpy().copy()

    def guard(self, label):
        ends = self.storage[[0, -1]].cpu().numpy()
        np.testing.assert_array_equal(ends, [self.sentinel, self.sentinel],
                                      err_msg=label + " GM guards")


class Runner:
    def __init__(self, library, device):
        import torch
        import torch_npu
        self.torch, self.torch_npu = torch, torch_npu
        torch.npu.set_device(device)
        self.device = f"npu:{device}"
        self.stream = torch.npu.current_stream(device)
        self.library_path = Path(library).resolve()
        self.library = ctypes.CDLL(str(self.library_path))
        # Keep every pointer and scalar in the exact documented C ABI order.
        self.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32]
        self.functions = {}
        self.coverage = {}
        for api in ("init", "get", "update"):
            self.bind(f"helios_sparse_{api}", [ctypes.c_uint32] + self.argtypes)
            for algorithm in ALGORITHMS:
                self.bind(algorithm.symbol(api), self.argtypes)
        self.config_size = self.library.helios_sparse_config_size
        self.config_size.argtypes = [ctypes.c_uint32]
        self.config_size.restype = ctypes.c_uint64
        for algorithm in ALGORITHMS:
            size = self.config_size(algorithm.kind)
            expected_size = ctypes.sizeof(algorithm.config_type)
            if size != expected_size:
                raise ValueError(f"{algorithm.name} standalone config ABI size: C={size}, ctypes={expected_size}")
        self.results = []
        self.current_calls = []
        self.selected_cases = []
        self.filters = {"algorithm": [], "case": []}
        self.context_failure = None
        self.active_stage = {}
        self.device_name = torch.npu.get_device_name(self.device)

    def bind(self, name, argtypes):
        function = getattr(self.library, name)
        function.argtypes, function.restype = argtypes, ctypes.c_int
        self.functions[name] = function
        self.coverage[name] = {"attempted": 0, "passed": 0, "failed": 0,
                               "error": 0, "max_abs_error": 0.0,
                               "max_rel_error": 0.0, "oracle_type": ORACLE_TYPE,
                               "rtol": RTOL, "atol": ATOL}

    def call(self, case, api, config, buffers, counts, step):
        symbol = case.algorithm.symbol(api) if case.named else f"helios_sparse_{api}"
        self.active_stage = {"api": symbol, "step": step}
        ptr = lambda buffer: buffer.tensor.data_ptr() if buffer is not None else None
        args = [self.stream.npu_stream, ctypes.byref(config),
                *[ptr(buffers[name]) for name in ("weights", "state0", "state1", "state2",
                                                 "grads", "output", "flags")],
                case.rows, case.dim, case.lr, case.batchsize, step,
                int(case.update_by_avg), case.queue_count, ptr(counts),
                int(case.ignore_zero_rows)]
        if not case.named:
            args.insert(0, case.algorithm.kind)
        self.coverage[symbol]["attempted"] += 1
        self.current_calls.append(symbol)
        # torch_npu queued tensor copies must finish before ctypes submits an
        # ACL kernel directly; also finish that kernel before host comparisons.
        self.stream.synchronize()
        status = self.functions[symbol](*args)
        self.stream.synchronize()
        if status != 0:
            raise RuntimeError(f"{symbol} returned launch status {status}")
        return symbol

    @staticmethod
    def compare(actual, expected, label, exact=False):
        if exact:
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32), err_msg=label)
        else:
            np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL,
                                       equal_nan=True, err_msg=label)
            # Preserve bit patterns wherever a write was rejected or left the
            # value unchanged. Checking only numeric NaN equality hides this.
        finite = np.isfinite(expected)
        error = np.abs(actual[finite].astype(np.float64) - expected[finite].astype(np.float64))
        scale = np.maximum(np.abs(expected[finite].astype(np.float64)), ATOL)
        return {"max_abs_error": float(error.max()) if error.size else 0.0,
                "max_rel_error": float((error / scale).max()) if error.size else 0.0,
                "finite_values": int(finite.sum()), "nonfinite_values": int((~finite).sum())}

    def snapshot_inputs(self, buffers, counts, expected_counts, label):
        self.stream.synchronize()
        result = {}
        for name, buffer in buffers.items():
            if buffer is not None:
                buffer.guard(label + ": " + name + " before launch")
                result[name] = buffer.numpy()
        if counts is not None:
            counts.guard(label + ": queue_counts before launch")
            np.testing.assert_array_equal(counts.numpy(), expected_counts,
                err_msg=label + ": queue counts before launch")
        return result

    @staticmethod
    def oracle_from_inputs(case, config, before):
        # This is still the independent NumPy oracle. Per-call predictions
        # start from actual inputs to check semantics and rejected-write bits;
        # the cumulative oracle remains separate and checks end-to-end math.
        oracle = Oracle(case.algorithm, config, before.get("weights"), case.rows, case.dim)
        oracle.states = [before[f"state{i}"].copy() for i in range(case.algorithm.state_count)]
        oracle.flags = before["flags"].copy()
        return oracle

    def verify_snapshot(self, buffers, oracle, expected_grads, expected_output,
                        label, before=None, readonly=(), retained=None,
                        copied_from=None, local_expected=None):
        expected = {"weights": oracle.weights, "grads": expected_grads,
                    "output": expected_output, "flags": oracle.flags}
        expected.update({f"state{i}": state for i, state in enumerate(oracle.states)})
        metrics = {}
        for name, value in expected.items():
            if value is None:
                continue
            actual = buffers[name].numpy()
            shared = (name == "state0" and oracle.algorithm.shared_state0) or (
                name == "state2" and oracle.algorithm.shared_state2)
            exact = name in ("flags", "grads") or shared
            metrics[name] = self.compare(actual, value, label + ": " + name, exact)
            if before is not None and name in readonly:
                self.compare(actual, before[name], label + ": read-only " + name + " input bits", True)
            if before is not None and retained is not None and name in retained:
                mask = retained[name]
                np.testing.assert_array_equal(actual.view(np.uint32)[mask],
                    before[name].view(np.uint32)[mask],
                    err_msg=label + ": rejected/skipped " + name + " input bits")
            if local_expected is not None and name in local_expected:
                metrics["local_input_" + name] = self.compare(actual, local_expected[name],
                    label + ": NumPy from actual inputs " + name, exact)
            if name == "output" and copied_from is not None:
                # get copies the device weights supplied to this call. Earlier
                # accepted math may differ by one ULP from cumulative NumPy.
                self.compare(actual, copied_from, label + ": copied device weight bits", True)
        for name, buffer in buffers.items():
            if buffer is not None:
                buffer.guard(label + ": " + name)
        return metrics

    @staticmethod
    def is_context_error(error):
        message = str(error).lower()
        return any(marker in message for marker in (
            "507035", "507014", "507015", "device error type", "aicore error",
            "aivec error", "vector core execution is abnormal", "vector core exception",
            "the inner error is reported as above", "out of bounds(exceeding 48 bits)"))

    def mark_context_error(self, case, error):
        if self.context_failure is None and self.is_context_error(error):
            self.context_failure = {"id": "device_context_1", "algorithm": case.algorithm.name,
                "case": case.name, **self.active_stage, "error": str(error),
                "classification": "first device fault; remaining cases were not launched"}

    def run(self, case):
        algorithm = case.algorithm
        config = config_for(algorithm, case.dim, case.config_overrides)
        weights, grads, counts_array = case.inputs()
        oracle = Oracle(algorithm, config, weights, case.rows, case.dim)
        output = np.full((case.rows, case.dim), F(-2718), dtype=np.float32)
        buffers = {"weights": None if weights is None else GuardedTensor(self.torch, weights, self.device),
                   "grads": GuardedTensor(self.torch, grads, self.device),
                   "output": GuardedTensor(self.torch, output, self.device),
                   "flags": GuardedTensor(self.torch, oracle.flags, self.device, True),
                   "state0": None, "state1": None, "state2": None}
        for i, state in enumerate(oracle.states):
            buffers[f"state{i}"] = GuardedTensor(self.torch, state, self.device)
        counts = None if counts_array is None else GuardedTensor(self.torch, counts_array, self.device, True)
        record = {"algorithm": algorithm.name, "kind": algorithm.kind, "name": case.name,
                  "rows": case.rows, "dim": case.dim, "steps": case.steps,
                  "queue_count": case.queue_count, "update_by_avg": case.update_by_avg,
                  "ignore_zero_rows": case.ignore_zero_rows, "stored_weights": case.stored_weights,
                  "oracle_type": ORACLE_TYPE, "config": {key: value.item() if isinstance(value, np.generic)
                    else value for key, value in config_values(config).items()},
                  "apis": [], "metrics": {}, "step_metrics": []}
        self.current_calls = []
        self.active_stage = {"api": "setup", "step": 0}
        try:
            before = self.snapshot_inputs(buffers, counts, counts_array, case.name + " init")
            symbol = self.call(case, "init", config, buffers, counts, case.current_step)
            oracle.init()
            record["step_metrics"].append({"api": symbol, "step": 0,
                "metrics": self.verify_snapshot(buffers, oracle, grads, output, case.name + " init",
                    before=before, readonly=("weights", "grads", "output", "flags"))})
            if case.state_pattern != "init":
                for i, state in enumerate(oracle.states):
                    if case.state_pattern == "negative" and i == 0:
                        state.fill(F(-0.5))
                    elif case.state_pattern == "nonfinite":
                        state[0, 0] = np.nan
                        if state.shape[1] > 1:
                            state[1, -1] = np.inf
                    buffers[f"state{i}"].tensor.copy_(self.torch.from_numpy(state.copy()))
            # Exercise get both immediately after init and after every update.
            before = self.snapshot_inputs(buffers, counts, counts_array, case.name + " get_initial")
            local_oracle = self.oracle_from_inputs(case, config, before)
            local_output = local_oracle.get(case.lr)
            symbol = self.call(case, "get", config, buffers, counts, case.current_step)
            output = oracle.get(case.lr)
            record["step_metrics"].append({"api": symbol, "step": 0,
                "metrics": self.verify_snapshot(buffers, oracle, grads, output,
                    case.name + " get_initial", before=before,
                    readonly=("weights", "state0", "state1", "state2", "grads"),
                    copied_from=before.get("weights"),
                    local_expected={"output": local_output, "flags": local_oracle.flags})})
            for step in range(case.steps):
                before = self.snapshot_inputs(buffers, counts, counts_array,
                    f"{case.name} update step={step + 1}")
                local_oracle = self.oracle_from_inputs(case, config, before)
                local_grads = local_oracle.update(before["grads"], case.lr, case.batchsize,
                    case.current_step + step, case.update_by_avg, case.queue_count,
                    counts_array, case.ignore_zero_rows)
                local_expected = {"flags": local_oracle.flags, "grads": local_grads}
                if local_oracle.weights is not None:
                    local_expected["weights"] = local_oracle.weights
                local_expected.update({f"state{i}": state for i, state in enumerate(local_oracle.states)})
                symbol = self.call(case, "update", config, buffers, counts, case.current_step + step)
                grads = oracle.update(grads, case.lr, case.batchsize,
                    case.current_step + step, case.update_by_avg, case.queue_count,
                    counts_array, case.ignore_zero_rows)
                record["step_metrics"].append({"api": symbol, "step": step + 1,
                    "metrics": self.verify_snapshot(buffers, oracle, grads, output,
                        f"{case.name} update step={step + 1}", before=before,
                        readonly=("output",),
                        retained={name: ~written for name, written in local_oracle.written.items()},
                        local_expected=local_expected)})
                before = self.snapshot_inputs(buffers, counts, counts_array,
                    f"{case.name} get step={step + 1}")
                local_oracle = self.oracle_from_inputs(case, config, before)
                local_output = local_oracle.get(case.lr)
                symbol = self.call(case, "get", config, buffers, counts, case.current_step + step)
                output = oracle.get(case.lr)
                record["step_metrics"].append({"api": symbol, "step": step + 1,
                    "metrics": self.verify_snapshot(buffers, oracle, grads, output,
                        f"{case.name} get step={step + 1}", before=before,
                        readonly=("weights", "state0", "state1", "state2", "grads"),
                        copied_from=before.get("weights"),
                        local_expected={"output": local_output, "flags": local_oracle.flags})})
            if counts is not None:
                counts.guard(case.name + ": queue_counts")
                np.testing.assert_array_equal(counts.numpy(), counts_array,
                    err_msg=case.name + ": read-only queue counts")
            record["status"] = "passed"
        except AssertionError as error:
            record["status"], record["error"] = "failed", str(error)
        except Exception as error:
            record["status"], record["error"] = "error", f"{type(error).__name__}: {error}"
            record["traceback"] = traceback.format_exc()
            self.mark_context_error(case, error)
            if self.context_failure is not None:
                record["context_failure_group"] = self.context_failure["id"]
                record["failure_stage"] = self.active_stage.copy()
        record["apis"] = list(dict.fromkeys(self.current_calls))
        for step_record in record["step_metrics"]:
            symbol = step_record["api"]
            for name, metric in step_record["metrics"].items():
                aggregate = record["metrics"].setdefault(name, {"max_abs_error": 0.0, "max_rel_error": 0.0})
                for key in aggregate:
                    aggregate[key] = max(aggregate[key], metric[key])
                self.coverage[symbol]["max_abs_error"] = max(
                    self.coverage[symbol]["max_abs_error"], metric["max_abs_error"])
                self.coverage[symbol]["max_rel_error"] = max(
                    self.coverage[symbol]["max_rel_error"], metric["max_rel_error"])
        # A case passes an API only if its checks and subsequent state use all
        # pass. A late failure must never count unverified calls as passing.
        for symbol in self.current_calls:
            self.coverage[symbol][record["status"]] += 1
        self.results.append(record)
        print(f"{record['status'].upper()} {algorithm.name}/{case.name} "
              f"rows={case.rows} dim={case.dim} steps={case.steps}", flush=True)
        if "error" in record:
            print(record["error"], flush=True)

    def report(self):
        counts = {status: sum(case["status"] == status for case in self.results)
                  for status in ("passed", "failed", "error", "not_run")}
        named_symbols = [algorithm.symbol(api) for algorithm in ALGORITHMS
                         for api in ("init", "get", "update")]
        covered = [symbol for symbol in named_symbols if self.coverage[symbol]["passed"] > 0]
        required = {case.algorithm.symbol(api) if case.named else f"helios_sparse_{api}"
                    for case in self.selected_cases for api in ("init", "get", "update")}
        selected_complete = bool(required) and all(self.coverage[symbol]["passed"] > 0 for symbol in required)
        complete = len(covered) == 36 and all(self.coverage[f"helios_sparse_{api}"]["passed"] > 0
            for api in ("init", "get", "update"))
        sources = [REPO / "golden/trainer/optimizer/cuda/common/cuda_optimizer/cuda_optimizer.h",
                   REPO / "golden/trainer/optimizer/cuda/common/cuda_utils/cuda_utils.cuh",
                   REPO / "src/trainer/optimizer/cuda/common/cuda_optimizer_impl/standalone_config.h",
                   Path(__file__)]
        sources += [REPO / f"golden/trainer/optimizer/cuda/impl/{a.name}/{a.name}.h" for a in ALGORITHMS]
        return {"timestamp": datetime.now().astimezone().isoformat(),
                "status": "passed" if counts["failed"] == counts["error"] == counts["not_run"] == 0
                    and selected_complete else "failed",
                "counts": counts, "oracle_type": ORACLE_TYPE,
                "rtol": RTOL, "atol": ATOL, "device": self.device,
                "device_name": self.device_name,
                "torch": self.torch.__version__, "torch_npu": self.torch_npu.__version__,
                "numpy": np.__version__, "library": str(self.library_path),
                "library_sha256": sha256(self.library_path),
                "source_sha256": {str(path.relative_to(REPO)): sha256(path) for path in sources},
                "config_abi": "standalone_config.h, NOT Erdos ABI",
                "config_layouts": {a.name: {"size": ctypes.sizeof(a.config_type),
                    "fields": {name: {"offset": getattr(a.config_type, name).offset,
                                       "size": ctypes.sizeof(dtype)}
                               for name, dtype in a.config_type._fields_}}
                    for a in ALGORITHMS},
                "coverage": {"required_named_functions": 36, "passed_named_functions": len(covered),
                             "complete": complete, "selected_complete": selected_complete,
                             "selected_required_functions": sorted(required),
                             "functions": self.coverage},
                "selection": {**self.filters, "selected_cases": len(self.selected_cases),
                              "full_suite": len(self.selected_cases) == len(list(cases()))},
                "context_failure_groups": [] if self.context_failure is None else [self.context_failure],
                "input_checks": "copy/read-only/rejected-write bits use actual prelaunch snapshots; "
                    "cumulative and per-call independent NumPy math both use unchanged tolerances",
                "cases": self.results}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_report(path, report):
    if path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def select_cases(algorithm_filters, case_filters):
    algorithm_filters = [token for entry in (algorithm_filters or []) for token in entry.split(",") if token]
    case_filters = [token for entry in (case_filters or []) for token in entry.split(",") if token]
    aliases = {a.name: a.name for a in ALGORITHMS}
    aliases.update({str(a.kind): a.name for a in ALGORITHMS})
    unknown = [value for value in algorithm_filters if value not in aliases]
    if unknown:
        raise ValueError("Unknown algorithm(s): " + ", ".join(unknown))
    wanted = {aliases[value] for value in algorithm_filters}
    selected = [case for case in cases()
                if (not wanted or case.algorithm.name in wanted) and
                (not case_filters or any(fnmatch.fnmatchcase(case.name, pattern) or
                    fnmatch.fnmatchcase(f"{case.algorithm.name}/{case.name}", pattern)
                    for pattern in case_filters))]
    if not selected:
        raise ValueError("No cases match the requested algorithm/case filters")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", help="Actual Ascend C sparse optimizer shared library")
    parser.add_argument("--device", type=int, default=0,
                        help="Logical NPU index after ASCEND_RT_VISIBLE_DEVICES")
    parser.add_argument("--report", help="JSON evidence destination on the data disk")
    parser.add_argument("--algorithm", action="append", help="Algorithm name or kind ID; repeat or comma-separate")
    parser.add_argument("--case", action="append", help="Case name or algorithm/case glob; repeat or comma-separate")
    parser.add_argument("--list-cases", action="store_true", help="Print selected cases without loading torch_npu")
    args = parser.parse_args()
    try:
        selected = select_cases(args.algorithm, args.case)
    except ValueError as error:
        parser.error(str(error))
    if args.list_cases:
        for case in selected:
            print(f"{case.algorithm.kind} {case.algorithm.name}/{case.name}")
        return 0
    if not args.library:
        parser.error("--library is required unless --list-cases is used")
    try:
        runner = Runner(args.library, args.device)
        runner.selected_cases = selected
        runner.filters = {"algorithm": args.algorithm or [], "case": args.case or []}
        for index, case in enumerate(selected):
            runner.active_stage = {"api": "setup", "step": 0}
            runner.current_calls = []
            try:
                runner.run(case)
            except Exception as error:
                # Setup/copy failures before a launch are evidence too. Keep
                # them separate from a mathematical mismatch and preserve the
                # remaining case inventory in the report.
                runner.results.append({"algorithm": case.algorithm.name,
                    "kind": case.algorithm.kind, "name": case.name,
                    "rows": case.rows, "dim": case.dim, "steps": case.steps,
                    "status": "error", "oracle_type": ORACLE_TYPE,
                    "apis": [], "metrics": {}, "step_metrics": [],
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc()})
                runner.mark_context_error(case, error)
                if runner.context_failure is not None:
                    runner.results[-1]["context_failure_group"] = runner.context_failure["id"]
                print(f"ERROR {case.algorithm.name}/{case.name}: {error}", flush=True)
            if runner.context_failure is not None:
                # Never submit more work to a device context after its first
                # fault. These are not independent optimizer failures.
                for pending in selected[index + 1:]:
                    runner.results.append({"algorithm": pending.algorithm.name,
                        "kind": pending.algorithm.kind, "name": pending.name,
                        "rows": pending.rows, "dim": pending.dim, "steps": pending.steps,
                        "status": "not_run", "oracle_type": ORACLE_TYPE,
                        "apis": [], "metrics": {}, "step_metrics": [],
                        "context_failure_group": runner.context_failure["id"],
                        "reason": "not launched after the first device-context fault"})
                print(f"ABORT device_context_1: {len(selected) - index - 1} remaining cases not launched", flush=True)
                break
        report = runner.report()
        write_report(args.report, report)
        print(f"RESULT {report['status']}: {report['counts']}; "
              f"named API coverage={report['coverage']['passed_named_functions']}/36", flush=True)
        return 0 if report["status"] == "passed" else 1
    except Exception as error:
        report = {"timestamp": datetime.now().astimezone().isoformat(),
                  "status": "error", "oracle_type": ORACLE_TYPE,
                  "library": str(Path(args.library).resolve()), "device": args.device,
                  "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()}
        write_report(args.report, report)
        print(f"ERROR {report['error']}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
