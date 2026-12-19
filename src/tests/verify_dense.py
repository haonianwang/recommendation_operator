#!/usr/bin/env python3
"""Verify all 26 dense exports against independent, typed NumPy formulas.

Example (run in the CANN/torch_npu environment):
    python3 src/tests/verify_dense.py --library src/build/libhelios_dense.so \
        --device npu:0 --report src/build/dense_verification.json

No CUDA execution is claimed. The oracle is a transcription of golden/optimizer,
including its float control fields, local rounding, rejection branches, and
FTML's beta2 = *beta1_ assignment. Original Erdos config headers are absent;
their float control-field contract is an explicit verification assumption.
All NPU payloads travel as byte tensors: torch performs no FP64 arithmetic.
--self-test exercises the oracle/comparator on CPU without loading torch or NPU.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[2]
GUARD = 5
F32 = np.dtype("float32")
F64 = np.dtype("float64")
ORACLE_TYPE = "independent_numpy_with_original_Cxx_intermediate_rounding"

# Argument order is independently declared from the original CUDA signatures.
# The only new prefix is stream/grid/block. Each remaining scalar is int32.
LAYOUT = {
    "ApplyAdaMomKernel": ["weights", "ms", "vs", "v_bias_corrections", "lr", "beta1", "beta2", "epsilon", "weight_decay", "grads"],
    "ApplyAdaNestKernel": ["weights", "ms", "vs", "g_prevs", "beta1_power", "beta2_power", "lr", "beta1", "beta2", "delta", "epsilon", "weight_decay", "grads"],
    "ApplyAssignKernel": ["weights", "grads"],
    "ApplyFTMLKernel": ["weights", "vs", "ds", "zs", "beta1_power", "beta2_power", "lr", "beta1", "beta2", "weight_decay", "epsilon", "grads"],
    "ApplyFTRLKernel": ["weights", "ns", "zs", "lr", "epsilon", "lambda1", "lambda2", "clip_state_value", "const_bias", "grads"],
    "ApplyRMSPropV2Kernel": ["weights", "vs", "lr", "beta2", "epsilon", "weight_decay", "ignore_zero_grad", "grads"],
    "ApplyRMSPropV2LambKernel1": ["weights", "vs", "updates", "w_norm_outputs", "u_norm_outputs", "lr", "beta2", "epsilon", "weight_decay", "ignore_zero_grad", "grads"],
    "ApplyRMSPropV2LambKernel2": ["ratio_output", "w_norm_outputs", "u_norm_outputs", "lr", "lamb_max_ratio", "lamb_eps"],
    "ApplyRMSPropV2LambKernel3": ["ratio_output", "weights", "updates"],
    "DenseUpdate_ADD": ["params", "update"],
    "DenseUpdate_SUB": ["params", "update"],
    "DenseUpdate_ASSIGN": ["params", "update"],
}
MUTABLE = {
    "ApplyAdaMomKernel": ["weights", "ms", "vs", "v_bias_corrections"],
    "ApplyAdaNestKernel": ["weights", "ms", "vs", "g_prevs"],
    "ApplyAssignKernel": ["weights"],
    "ApplyFTMLKernel": ["weights", "vs", "ds", "zs", "beta1_power", "beta2_power"],
    "ApplyFTRLKernel": ["weights", "ns", "zs"],
    "ApplyRMSPropV2Kernel": ["weights", "vs"],
    "ApplyRMSPropV2LambKernel1": ["vs", "updates", "w_norm_outputs", "u_norm_outputs"],
    "ApplyRMSPropV2LambKernel2": ["ratio_output"],
    "ApplyRMSPropV2LambKernel3": ["weights"],
    "DenseUpdate_ADD": ["params"],
    "DenseUpdate_SUB": ["params"],
    "DenseUpdate_ASSIGN": ["params"],
}
SOURCES = {
    "ApplyAdaMomKernel": ["tensorflow/adamom_op/adamom_op.cu", "impl/adamom/adamom.h"],
    "ApplyAdaNestKernel": ["tensorflow/adanest_op/adanest_op.cu", "impl/adanest/adanest.h"],
    "ApplyAssignKernel": ["tensorflow/assign_op/assign_op.cu", "impl/assign/assign.h"],
    "ApplyFTMLKernel": ["tensorflow/ftml_op/ftml_op.cu", "impl/ftml/ftml.h"],
    "ApplyFTRLKernel": ["tensorflow/ftrl_op/ftrl_op.cu", "impl/ftrl/ftrl.h"],
    "ApplyRMSPropV2Kernel": ["tensorflow/rmsprop_v2_op/rmsprop_v2_op.cu", "impl/rmsprop_v2/rmsprop_v2.h"],
    "ApplyRMSPropV2LambKernel1": ["tensorflow/rmsprop_v2_lamb_op/rmsprop_v2_lamb_op.cu", "impl/rmsprop_v2/rmsprop_v2.h", "impl/lamb/lamb.cuh"],
    "ApplyRMSPropV2LambKernel2": ["tensorflow/rmsprop_v2_lamb_op/rmsprop_v2_lamb_op.cu", "impl/lamb/lamb.cuh"],
    "ApplyRMSPropV2LambKernel3": ["tensorflow/rmsprop_v2_lamb_op/rmsprop_v2_lamb_op.cu", "impl/sgd/sgd.h"],
    "DenseUpdate_ADD": ["tensorflow/dense_update_functor/dense_update_functor.cu"],
    "DenseUpdate_SUB": ["tensorflow/dense_update_functor/dense_update_functor.cu"],
    "DenseUpdate_ASSIGN": ["tensorflow/dense_update_functor/dense_update_functor.cu"],
}


def fp(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=F32)


def binary(a: Any, b: Any, operation: Any) -> np.ndarray:
    """Use C++ float/double promotion, independent of NumPy weak scalars."""
    a, b = np.asarray(a), np.asarray(b)
    dtype = np.promote_types(a.dtype, b.dtype)
    return operation(a.astype(dtype, copy=False), b.astype(dtype, copy=False), dtype=dtype)


def add(a: Any, b: Any) -> np.ndarray:
    return binary(a, b, np.add)


def sub(a: Any, b: Any) -> np.ndarray:
    return binary(a, b, np.subtract)


def mul(a: Any, b: Any) -> np.ndarray:
    return binary(a, b, np.multiply)


def div(a: Any, b: Any) -> np.ndarray:
    return binary(a, b, np.divide)


def finite(*values: Any) -> np.ndarray:
    result = np.ones(np.broadcast_shapes(*(np.shape(v) for v in values)), dtype=bool)
    for value in values:
        result &= np.isfinite(value)
    return result


def warp_tree(values: np.ndarray) -> np.generic:
    """Defined full CUDA warp reduction, in its original pairwise order."""
    lanes = np.zeros(32, dtype=values.dtype)
    lanes[:len(values)] = values
    for offset in (16, 8, 4, 2, 1):
        lanes[:offset] = add(lanes[:offset], lanes[offset:2 * offset])
    return lanes[0]


def block_sum(thread_values: np.ndarray) -> np.generic:
    if len(thread_values) % 32 or len(thread_values) > 1024:
        raise ValueError("Lamb tests require complete 32-lane warps and block <= 1024")
    warp_sums = np.asarray([warp_tree(w) for w in thread_values.reshape(-1, 32)], dtype=thread_values.dtype)
    return warp_tree(warp_sums)


def norm_partials(value: np.ndarray, grid: int, block: int) -> np.ndarray:
    """Thread-strided square sums followed by the CUDA warp/block tree."""
    sums = np.zeros((grid, block), dtype=value.dtype)
    stripe = grid * block
    for start in range(0, len(value), stripe):
        chunk = value[start:start + stripe]
        contribution = np.zeros(stripe, dtype=value.dtype)
        contribution[:len(chunk)] = mul(chunk, chunk)
        sums = add(sums, contribution.reshape(grid, block))
    return np.asarray([block_sum(s) for s in sums], dtype=value.dtype)


def post_sum(value: np.ndarray, block: int) -> np.generic:
    sums = np.zeros(block, dtype=value.dtype)
    for start in range(0, len(value), block):
        chunk = value[start:start + block]
        sums[:len(chunk)] = add(sums[:len(chunk)], chunk)
    return block_sum(sums)


@dataclass(frozen=True)
class Case:
    api: str
    dtype: np.dtype
    compute: np.dtype | None
    scenario: str
    count: int
    iterations: int
    grid: int = 7
    block: int = 64

    @property
    def export(self) -> str:
        suffix = "f32" if self.dtype == F32 else "f64"
        if self.compute is not None:
            suffix += "_compute_" + ("f32" if self.compute == F32 else "f64")
        return "helios_" + self.api + "_" + suffix

    @property
    def id(self) -> str:
        return f"{self.export}/{self.scenario}/n{self.count}/g{self.grid}/b{self.block}"


def lengths(case: Case) -> dict[str, int]:
    result = {name: 1 for name in LAYOUT[case.api]}
    vectors = {"weights", "params", "ms", "vs", "v_bias_corrections", "g_prevs", "ds", "zs", "ns", "grads", "updates", "update"}
    result.update({name: case.count for name in result if name in vectors})
    if case.api == "ApplyFTMLKernel":
        result.update(beta1_power=case.count, beta2_power=case.count)
    if case.api == "ApplyRMSPropV2LambKernel1":
        result.update(w_norm_outputs=case.grid, u_norm_outputs=case.grid)
    if case.api == "ApplyRMSPropV2LambKernel2":
        result.update(w_norm_outputs=case.count, u_norm_outputs=case.count)
    return result


def padded(value: Any, dtype: np.dtype) -> np.ndarray:
    values = np.asarray(value, dtype=dtype).reshape(-1)
    guard = np.ones(GUARD, dtype=bool) if dtype == np.dtype(bool) else np.asarray([17.125, -29.375, 41.625, -53.875, 67.0625], dtype=dtype)
    return np.concatenate((values, guard))


def make_inputs(case: Case) -> dict[str, np.ndarray]:
    seed = 1907 + list(LAYOUT).index(case.api) * 131 + case.count
    rng = np.random.default_rng(seed)
    n = case.count
    base = rng.uniform(-1.5, 1.5, n).astype(case.dtype)
    grads = rng.uniform(-.8, .8, n).astype(case.dtype)
    if n:
        grads[::7] = 0
    vector = {
        "weights": base,
        "params": base.copy(),
        "ms": rng.uniform(-.3, .3, n),
        "vs": rng.uniform(.15, .7, n),
        "ns": rng.uniform(.1, .6, n),
        "ds": rng.uniform(.1, .6, n),
        "zs": rng.uniform(-.5, .5, n),
        "g_prevs": rng.uniform(-.1, .1, n),
        "v_bias_corrections": rng.uniform(.8, 1.8, n),
        "grads": grads,
        "update": grads.copy(),
        "updates": grads.copy(),
    }
    scalar = {
        "lr": .037123456789123,
        "beta1": .830123456789,
        "beta2": .971234567891,
        "delta": .231234567891,
        "epsilon": .0000123456789123,
        "weight_decay": .019123456789,
        "beta1_power": .681234567891,
        "beta2_power": .811234567891,
        "lambda1": .15,
        "lambda2": .071234567891,
        "clip_state_value": .4,
        "const_bias": .121234567891,
        "lamb_max_ratio": 2.031234567891,
        "lamb_eps": .00011234567891,
        "ratio_output": .137123456789,
        "ignore_zero_grad": case.scenario in {"zero_gradient", "chain_zero_gradient"},
    }
    if case.api == "ApplyFTMLKernel":
        vector["beta1_power"] = rng.uniform(.45, .9, n)
        vector["beta2_power"] = rng.uniform(.55, .95, n)
    if case.api == "ApplyFTRLKernel" and n >= 4:
        # With grad=0, equality at +/-lambda1 chooses const_bias, strictly.
        boundary = float(np.float32(scalar["lambda1"]))
        vector["zs"][:4] = [boundary, -boundary, .5, -.5]
        vector["grads"][:4] = 0
    if case.api == "ApplyRMSPropV2LambKernel1":
        vector["updates"] = np.full(n, .375, dtype=case.dtype)
        vector["w_norm_outputs"] = np.full(case.grid, -3.25)
        vector["u_norm_outputs"] = np.full(case.grid, -7.5)
    if case.api == "ApplyRMSPropV2LambKernel2":
        vector["w_norm_outputs"] = rng.uniform(.5, 2, n)
        vector["u_norm_outputs"] = rng.uniform(.02, .1, n)
        scalar["ratio_output"] = -3.25
    if case.scenario.endswith("zero_gradient"):
        for key in ("grads", "updates", "update"):
            if key in vector:
                vector[key] = np.zeros(n)
        if case.api == "ApplyRMSPropV2LambKernel2":
            vector["w_norm_outputs"] = np.zeros(n)
            vector["u_norm_outputs"] = np.zeros(n)
    if case.scenario in {"nonfinite", "chain_nonfinite"} and n >= 9:
        exceptional = [np.nan, np.inf, -np.inf, 1e300 if case.dtype == F64 else 1e30]
        for key in ("grads", "updates", "update"):
            vector[key][:4] = exceptional
        vector["weights"][4] = np.nan
        vector["params"][4] = np.nan
        vector["vs"][5:8] = [np.nan, np.inf, -3]
        vector["ns"][5:8] = [np.nan, np.inf, -3]
        if case.api == "ApplyFTMLKernel":
            vector["beta1_power"][8] = 1
        if case.api == "ApplyRMSPropV2LambKernel2":
            vector["w_norm_outputs"][0] = np.nan
            vector["u_norm_outputs"][1] = np.inf
    if case.scenario == "invalid_state" and n >= 9:
        vector["vs"][:3] = [-3, np.nan, np.inf]
        vector["ns"][:3] = [-3, np.nan, np.inf]
        vector["v_bias_corrections"][:3] = [0, np.nan, np.inf]
        if case.api == "ApplyFTMLKernel":
            vector["beta1_power"][:3] = [1, np.nan, np.inf]
            vector["beta2_power"][:3] = [1, np.nan, np.inf]
    if case.scenario == "precision_bits":
        vector["weights"] = 1 + np.arange(1, n + 1, dtype=F64) * 2.0 ** -31
        vector["params"] = vector["weights"].copy()
        fine = .125 + np.arange(1, n + 1, dtype=F64) * 2.0 ** -34
        for key in ("grads", "updates", "update"):
            vector[key] = fine.copy()
        for key in ("vs", "ns", "ms", "ds", "zs", "g_prevs", "v_bias_corrections"):
            vector[key] = .3 + np.arange(1, n + 1, dtype=F64) * 2.0 ** -33
    if case.api == "ApplyRMSPropV2LambKernel2":
        if case.scenario in {"infinite_norm_capped", "infinite_norm_uncapped"}:
            vector["w_norm_outputs"][0] = np.inf
            if case.scenario.endswith("uncapped"):
                scalar["lamb_max_ratio"] = 0
        if case.scenario == "zero_denominator":
            vector["w_norm_outputs"][:] = 0
            vector["u_norm_outputs"][:] = 0
            scalar["lamb_eps"] = scalar["lamb_max_ratio"] = 0
    result = {}
    for name, count in lengths(case).items():
        dtype = np.dtype(bool) if name == "ignore_zero_grad" else case.dtype
        value = vector[name] if name in vector else np.full(count, scalar[name])
        result[name] = padded(value, dtype)
    return result


def next_gradient(case: Case, original: np.ndarray, iteration: int) -> np.ndarray:
    value = original.copy()
    if iteration and not case.scenario.endswith("zero_gradient"):
        normal = np.isfinite(value)
        # Independent gradients every step; exceptional values retain their branch.
        value[normal] = add(mul(value[normal], np.asarray(-.7 if iteration % 2 else 1.13, dtype=case.dtype)), np.asarray(.0123 * iteration, dtype=case.dtype))
    return value


def oracle_step(case: Case, arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Mutate only original output fields; return masks that require exact retention."""
    n, dtype = case.count, case.dtype
    wt = lambda value: np.asarray(value, dtype=dtype)
    one = fp(1)
    active = {name: value[:lengths(case)[name]] for name, value in arrays.items() if name in LAYOUT[case.api]}
    control = lambda name: fp(active[name][0])
    exact: dict[str, np.ndarray] = {}

    def commit(valid: np.ndarray, **updates: np.ndarray) -> None:
        for name, value in updates.items():
            active[name][valid] = value[valid]
            exact[name] = ~valid

    with np.errstate(all="ignore"):
        if case.api.startswith("DenseUpdate_"):
            operation = case.api.rsplit("_", 1)[1]
            if operation == "ADD":
                active["params"][:] = add(active["params"], active["update"])
            elif operation == "SUB":
                active["params"][:] = sub(active["params"], active["update"])
            else:
                active["params"][:] = active["update"]
            return exact
        if case.api == "ApplyAssignKernel":
            valid = np.isfinite(active["grads"])
            commit(valid, weights=active["grads"])
            return exact
        if case.api == "ApplyRMSPropV2LambKernel2":
            w_norm = np.sqrt(post_sum(active["w_norm_outputs"], case.block))
            u_norm = np.sqrt(post_sum(active["u_norm_outputs"], case.block))
            ratio = fp(div(w_norm, add(u_norm, control("lamb_eps"))))
            if control("lamb_max_ratio") > fp(0):
                # std::min(ratio,max): NaN ratio survives; +Inf can be capped.
                if control("lamb_max_ratio") < ratio:
                    ratio = control("lamb_max_ratio")
            if not np.isfinite(ratio):
                ratio = fp(1)
            active["ratio_output"][0] = mul(ratio, control("lr"))
            return exact
        if case.api == "ApplyRMSPropV2LambKernel3":
            lr = control("ratio_output")  # SGD's float lr parameter.
            # config.weight_decay == 0; preserve 0 * NaN/Inf semantics.
            grad = wt(add(active["updates"], mul(fp(0), active["weights"])))
            new_w = sub(active["weights"], mul(lr, grad))
            commit(np.isfinite(new_w), weights=new_w)
            return exact

        weights, grads = active["weights"].copy(), active["grads"]
        lr = control("lr") if "lr" in active else fp(1)
        epsilon = control("epsilon") if "epsilon" in active else fp(0)
        if case.api == "ApplyAdaMomKernel":
            beta1, beta2 = control("beta1"), control("beta2")
            dx = fp(add(grads, mul(control("weight_decay"), weights)))
            new_v = wt(add(mul(beta2, active["vs"]), mul(dx, dx)))
            new_bc = wt(add(mul(beta2, active["v_bias_corrections"]), one))
            new_m = wt(add(mul(active["ms"], beta1), mul(dx, sub(one, beta1))))
            eta = fp(mul(lr, np.sqrt(div(one, add(div(new_v, new_bc), epsilon)))))
            new_w = wt(sub(weights, mul(eta, new_m)))
            valid = finite(new_m, new_v, new_w) & (new_v >= 0)
            commit(valid, weights=new_w, ms=new_m, vs=new_v, v_bias_corrections=new_bc)
        elif case.api == "ApplyAdaNestKernel":
            beta1, beta2, delta = control("beta1"), control("beta2"), control("delta")
            b1power, b2power = control("beta1_power"), control("beta2_power")
            m_bias = wt(add(add(beta1, delta), div(mul(sub(add(beta1, delta), one), sub(beta1, b1power)), sub(one, beta1))))
            v_bias = wt(div(sub(one, b2power), sub(one, beta2)))
            eta = wt(div(lr, m_bias))
            dx = wt(add(grads, mul(control("weight_decay"), weights)))
            new_m = wt(add(mul(beta1, sub(add(active["ms"], dx), active["g_prevs"])), mul(delta, dx)))
            new_v = wt(add(mul(beta2, active["vs"]), mul(dx, dx)))
            new_w = wt(sub(weights, div(mul(new_m, eta), np.sqrt(add(div(new_v, v_bias), epsilon)))))
            valid = finite(new_m, new_v, new_w) & (new_v >= 0)
            commit(valid, weights=new_w, ms=new_m, vs=new_v, g_prevs=dx)
        elif case.api == "ApplyFTMLKernel":
            # Original CUDA intentionally reads beta1_ for BOTH config fields.
            beta1 = beta2 = control("beta1")
            local_lr = fp(div(lr, sub(wt(1), active["beta1_power"])))
            grad = wt(add(grads, mul(control("weight_decay"), weights)))
            new_v = wt(add(mul(beta2, active["vs"]), mul(mul(sub(one, beta2), grad), grad)))
            new_d = wt(div(add(np.sqrt(div(new_v, sub(wt(1), active["beta2_power"]))), epsilon), local_lr))
            sigma = wt(sub(new_d, mul(beta1, active["ds"])))
            new_z = wt(sub(add(mul(beta1, active["zs"]), mul(sub(one, beta1), grad)), mul(sigma, weights)))
            new_w = wt(div(-new_z, new_d))
            valid = finite(new_w, new_v, new_d, new_z)
            commit(valid, weights=new_w, vs=new_v, ds=new_d, zs=new_z,
                   beta1_power=wt(mul(active["beta1_power"], beta1)),
                   beta2_power=wt(mul(active["beta2_power"], beta2)))
        elif case.api == "ApplyFTRLKernel":
            old_n, old_z = active["ns"].copy(), active["zs"].copy()
            new_n = add(old_n, mul(grads, grads))
            sigma = div(sub(np.sqrt(new_n), np.sqrt(old_n)), lr)
            new_z = sub(add(old_z, grads), mul(sigma, weights))
            clip = control("clip_state_value")
            if clip > fp(0):
                new_n = np.where(new_n > clip, wt(clip), new_n).astype(dtype)
            bias, lambda1, lambda2 = control("const_bias"), control("lambda1"), control("lambda2")
            sign = fp((new_z > 0).astype(np.int32) - (new_z < 0).astype(np.int32))
            candidate = div(-sub(new_z, mul(sign, lambda1)), add(div(add(epsilon, np.sqrt(new_n)), lr), lambda2))
            new_w = np.where(np.abs(new_z) > lambda1, candidate, wt(bias)).astype(dtype)
            new_w = np.where(np.isfinite(new_w), new_w, wt(bias)).astype(dtype)
            # FTRL stores weights BEFORE rejecting invalid n/z, unlike other ops.
            active["weights"][:] = new_w
            valid = (new_n >= 0) & finite(new_n, new_z)
            commit(valid, ns=new_n, zs=new_z)
        elif case.api in {"ApplyRMSPropV2Kernel", "ApplyRMSPropV2LambKernel1"}:
            # Lamb1 calls the overload whose ComputeT default is double.
            compute = F64 if case.compute is None else case.compute
            ct = lambda value: np.asarray(value, dtype=compute)
            zero_skip = (grads == 0) & bool(active["ignore_zero_grad"][0])
            wd = np.where(zero_skip, fp(0), control("weight_decay")).astype(F32)
            beta2 = np.where(zero_skip, one, control("beta2")).astype(F32)
            dx = ct(add(grads, mul(ct(wd), weights)))
            new_v = wt(add(mul(ct(beta2), active["vs"]), mul(dx, dx)))
            denominator = add(np.sqrt(new_v), epsilon)
            if case.api == "ApplyRMSPropV2Kernel":
                eta = ct(div(ct(lr), denominator))
                new_w = wt(sub(weights, mul(eta, dx)))
                valid = finite(new_v, new_w) & (new_v >= 0)
                commit(valid, vs=new_v, weights=new_w)
                for name in ("vs", "weights"):
                    exact[name] |= zero_skip
            else:
                dx = ct(div(dx, denominator))
                valid = finite(new_v, dx) & (new_v >= 0)
                commit(valid, vs=new_v, updates=wt(dx))
                exact["vs"] |= zero_skip
                active["w_norm_outputs"][:] = norm_partials(weights, case.grid, case.block)
                active["u_norm_outputs"][:] = norm_partials(active["updates"], case.grid, case.block)
        else:
            raise ValueError("Unknown API " + case.api)
    return exact


def tolerance(case: Case, output: str) -> dict[str, Any]:
    if case.api.startswith("DenseUpdate_") or case.api == "ApplyAssignKernel":
        return {"atol": 0.0, "rtol": 0.0, "reason": "copy or one correctly rounded add/subtract; exact finite results"}
    if case.dtype == F64:
        return {"atol": 2e-13, "rtol": 2e-12, "reason": "double storage with explicit original float intermediates; permits double rounding, rejects float demotion"}
    if output in {"w_norm_outputs", "u_norm_outputs"}:
        return {"atol": 2e-6, "rtol": 2e-6, "reason": "float square/sum reduction in original 32-lane CUDA tree"}
    return {"atol": 8e-7, "rtol": 3e-6, "reason": "at most four float optimizer updates with sqrt/division and possible FMA contraction; all elements must match"}


def compare(actual: np.ndarray, expected: np.ndarray, limits: dict[str, Any], exact_mask: np.ndarray | None = None) -> dict[str, Any]:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return {"passed": False, "error": "shape/dtype mismatch", "actual_shape": list(actual.shape), "expected_shape": list(expected.shape)}
    exceptional = (np.isnan(actual) == np.isnan(expected)) & (np.isposinf(actual) == np.isposinf(expected)) & (np.isneginf(actual) == np.isneginf(expected))
    both_finite = np.isfinite(actual) & np.isfinite(expected)
    af = actual[both_finite].astype(np.longdouble)
    ef = expected[both_finite].astype(np.longdouble)
    error = np.abs(af - ef)
    budget = np.longdouble(limits["atol"]) + np.longdouble(limits["rtol"]) * np.abs(ef)
    finite_match = error <= budget
    same_zero_sign = (actual != 0) | (expected != 0) | (np.signbit(actual) == np.signbit(expected))
    exact_failures = 0
    bad = ~exceptional | ~same_zero_sign
    bad[both_finite] |= ~finite_match
    if exact_mask is not None:
        itemsize = actual.dtype.itemsize
        a_bytes = np.ascontiguousarray(actual[exact_mask]).view(np.uint8).reshape(-1, itemsize)
        e_bytes = np.ascontiguousarray(expected[exact_mask]).view(np.uint8).reshape(-1, itemsize)
        exact_bad = np.any(a_bytes != e_bytes, axis=1)
        exact_failures = int(np.count_nonzero(exact_bad))
        bad[exact_mask] |= exact_bad
    finite_failures = int(np.count_nonzero(~finite_match))
    class_failures = int(np.count_nonzero(~exceptional))
    zero_sign_failures = int(np.count_nonzero(~same_zero_sign))
    matched = int(np.count_nonzero(exceptional & ~both_finite)) + int(np.count_nonzero(finite_match))
    normalized = error / np.maximum(np.abs(ef), np.longdouble(limits["atol"]) or np.longdouble(np.finfo(expected.dtype).tiny))
    def number(value: Any) -> float | str:
        value = float(value)
        if math.isfinite(value):
            return value
        return "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")

    failures = np.flatnonzero(bad)[:8]
    return {
        "passed": not (finite_failures or class_failures or exact_failures or zero_sign_failures),
        "count": int(actual.size), "finite_count": int(np.count_nonzero(both_finite)),
        "matched_ratio": float(matched / actual.size) if actual.size else 1.0,
        "required_matched_ratio": 1.0,
        "max_abs_error": number(np.max(error)) if error.size else 0.0,
        "max_rel_error": number(np.max(normalized)) if error.size else 0.0,
        "finite_failures": finite_failures, "nonfinite_class_failures": class_failures,
        "exact_retention_failures": exact_failures, "zero_sign_failures": zero_sign_failures,
        "expected_nan": int(np.count_nonzero(np.isnan(expected))),
        "expected_posinf": int(np.count_nonzero(np.isposinf(expected))),
        "expected_neginf": int(np.count_nonzero(np.isneginf(expected))),
        "exact_retention_count": int(np.count_nonzero(exact_mask)) if exact_mask is not None else 0,
        "first_failures": [{"index": int(index), "actual": number(actual[index]), "expected": number(expected[index])} for index in failures],
        **limits,
    }


class NpuLibrary:
    def __init__(self, library: Path, device: str):
        import torch
        import torch_npu  # noqa: F401 -- register NPU runtime
        self.torch = torch
        self.device = "npu:" + device if device.isdigit() else device
        if not torch.npu.is_available():
            raise RuntimeError("torch_npu reports no available NPU")
        torch.npu.set_device(self.device)
        self.library = ctypes.CDLL(str(library.resolve()))
        self.functions = {}
        self.synchronizations = 0

    def upload(self, value: np.ndarray):
        # uint8 storage preserves IEEE FP64 bits without native NPU FP64 ops.
        payload = np.ascontiguousarray(value).view(np.uint8).reshape(-1).copy()
        return self.torch.from_numpy(payload).to(self.device)

    def download(self, tensor: Any, reference: np.ndarray) -> np.ndarray:
        payload = tensor.cpu().numpy()
        return payload.view(reference.dtype).reshape(reference.shape).copy()

    def synchronize(self) -> None:
        self.torch.npu.synchronize()
        self.synchronizations += 1

    def launch(self, case: Case, tensors: dict[str, Any]) -> None:
        if case.export not in self.functions:
            fn = getattr(self.library, case.export)
            trailing_log = case.api.startswith("Apply") and case.api != "ApplyRMSPropV2LambKernel2"
            fn.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32] + [ctypes.c_void_p] * len(LAYOUT[case.api]) + ([ctypes.c_int32] if trailing_log else [])
            fn.restype = None
            self.functions[case.export] = fn
        self.synchronize()  # finish input transfers, including updated gradients.
        stream = int(self.torch.npu.current_stream().npu_stream)
        arguments = [ctypes.c_void_p(stream), case.grid, case.block, case.count]
        arguments.extend(ctypes.c_void_p(tensors[name].data_ptr()) for name in LAYOUT[case.api])
        if case.api.startswith("Apply") and case.api != "ApplyRMSPropV2LambKernel2":
            arguments.append(97)  # nonzero nan_log_interval, original int ABI.
        self.functions[case.export](*arguments)
        self.synchronize()  # surface device failures before any CPU comparison.


def inspect_outputs(runtime: NpuLibrary, case: Case, expected: dict[str, np.ndarray], tensors: dict[str, Any], exact: dict[str, np.ndarray], readonly_before: dict[str, bytes] | None = None, retention_before: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
    checks = {}
    guard_ok = readonly_ok = True
    sizes = lengths(case)
    for name in LAYOUT[case.api]:
        actual = runtime.download(tensors[name], expected[name])
        count = sizes[name]
        if name in MUTABLE[case.api]:
            guard = actual[count:].tobytes() == expected[name][count:].tobytes()
            guard_ok &= guard
            checks[name] = compare(actual[:count], expected[name][:count], tolerance(case, name))
            mask = exact.get(name)
            if mask is not None and np.any(mask):
                if retention_before is None or name not in retention_before:
                    raise ValueError("Missing actual prelaunch retention baseline for " + name)
                before = retention_before[name][:count]
                itemsize = actual.dtype.itemsize
                a_bytes = np.ascontiguousarray(actual[:count][mask]).view(np.uint8).reshape(-1, itemsize)
                b_bytes = np.ascontiguousarray(before[mask]).view(np.uint8).reshape(-1, itemsize)
                failures = np.any(a_bytes != b_bytes, axis=1)
                checks[name]["exact_retention_count"] = int(np.count_nonzero(mask))
                checks[name]["exact_retention_failures"] = int(np.count_nonzero(failures))
                checks[name]["passed"] &= not bool(np.any(failures))
            checks[name]["guard_unchanged"] = guard
            checks[name]["passed"] &= guard
        else:
            baseline = readonly_before[name] if readonly_before is not None else expected[name].tobytes()
            unchanged = actual.tobytes() == baseline
            readonly_ok &= unchanged
    return {"passed": guard_ok and readonly_ok and all(v["passed"] for v in checks.values()), "guard_unchanged": guard_ok, "readonly_inputs_unchanged": readonly_ok, "outputs": checks}


def metadata(case: Case) -> dict[str, Any]:
    return {"case": case.id, "api": case.api, "export": case.export, "dtype": case.dtype.name,
            "compute_dtype": case.compute.name if case.compute is not None else ("float64_default" if case.api == "ApplyRMSPropV2LambKernel1" else "original_mixed_types"),
            "scenario": case.scenario, "count": case.count, "grid": case.grid, "block": case.block,
            "iterations": case.iterations, "oracle_type": ORACLE_TYPE}


def run_case(runtime: NpuLibrary, case: Case) -> dict[str, Any]:
    record = metadata(case)
    record["steps"] = []
    try:
        expected = make_inputs(case)
        tensors = {name: runtime.upload(value) for name, value in expected.items()}
        gradient = next((name for name in ("grads", "update", "updates") if name in LAYOUT[case.api] and name not in MUTABLE[case.api]), None)
        original_gradient = expected[gradient][:case.count].copy() if gradient else None
        for iteration in range(case.iterations):
            if gradient:
                expected[gradient][:case.count] = next_gradient(case, original_gradient, iteration)
                tensors[gradient] = runtime.upload(expected[gradient])
            exact = oracle_step(case, expected)
            retention_before = {name: runtime.download(tensors[name], expected[name])
                                for name, mask in exact.items() if np.any(mask)}
            runtime.launch(case, tensors)
            result = inspect_outputs(runtime, case, expected, tensors, exact, retention_before=retention_before)
            record["steps"].append({"iteration": iteration + 1, **result})
        record["status"] = "PASS" if all(s["passed"] for s in record["steps"]) else "FAIL"
    except Exception as error:
        record.update(status="ERROR", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    return record


def run_chain(runtime: NpuLibrary, dtype: np.dtype, scenario: str, count: int, iterations: int) -> list[dict[str, Any]]:
    """Execute the real Lamb1 -> Lamb2 -> Lamb3 dependency on shared buffers."""
    c1 = Case("ApplyRMSPropV2LambKernel1", dtype, None, scenario, count, iterations, 32, 64)
    c2 = Case("ApplyRMSPropV2LambKernel2", dtype, None, scenario, 32, iterations, 1, 32)
    c3 = Case("ApplyRMSPropV2LambKernel3", dtype, None, scenario, count, iterations, 32, 64)
    cases = (c1, c2, c3)
    records = [{**metadata(c), "chain": f"Lamb/{dtype.name}/{scenario}/n{count}", "steps": []} for c in cases]
    try:
        expected = make_inputs(c1)
        extras = make_inputs(c2)
        for key in ("ratio_output", "lamb_max_ratio", "lamb_eps"):
            expected[key] = extras[key]
        tensors = {name: runtime.upload(value) for name, value in expected.items()}
        original_gradient = expected["grads"][:count].copy()
        for iteration in range(iterations):
            expected["grads"][:count] = next_gradient(c1, original_gradient, iteration)
            tensors["grads"] = runtime.upload(expected["grads"])
            for index, case in enumerate(cases):
                # Earlier stages may differ within tolerance. Compare readonly
                # inputs with their actual prelaunch bytes, while formulas still
                # derive solely from the independent CPU state.
                readonly_before = {name: runtime.download(tensors[name], expected[name]).tobytes()
                                   for name in LAYOUT[case.api] if name not in MUTABLE[case.api]}
                exact = oracle_step(case, expected)
                retention_before = {name: runtime.download(tensors[name], expected[name])
                                    for name, mask in exact.items() if np.any(mask)}
                runtime.launch(case, tensors)
                result = inspect_outputs(runtime, case, expected, tensors, exact, readonly_before, retention_before)
                records[index]["steps"].append({"iteration": iteration + 1, **result})
        for record in records:
            record["status"] = "PASS" if all(s["passed"] for s in record["steps"]) else "FAIL"
    except Exception as error:
        for record in records:
            record.update(status="ERROR", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    return records


def all_cases() -> list[Case]:
    result = []
    stateful = {"ApplyAdaMomKernel", "ApplyAdaNestKernel", "ApplyFTMLKernel", "ApplyFTRLKernel", "ApplyRMSPropV2Kernel", "ApplyRMSPropV2LambKernel1"}
    scenarios = [("regular", 257, 4), ("single_element", 1, 2), ("empty", 0, 1), ("zero_gradient", 37, 3), ("nonfinite", 37, 2)]
    for api in LAYOUT:
        for dtype in (F32, F64):
            computes = (F32, F64) if api == "ApplyRMSPropV2Kernel" else (None,)
            for compute in computes:
                specific = list(scenarios)
                if api in stateful:
                    specific.append(("invalid_state", 37, 1))
                if dtype == F64:
                    specific.append(("precision_bits", 37, 3))
                if api == "ApplyRMSPropV2LambKernel2":
                    specific.extend([(s, 37, 1) for s in ("infinite_norm_capped", "infinite_norm_uncapped", "zero_denominator")])
                for scenario, count, iterations in specific:
                    grid = 32 if api == "ApplyRMSPropV2LambKernel1" else (1 if api == "ApplyRMSPropV2LambKernel2" else 7)
                    result.append(Case(api, dtype, compute, scenario, count, iterations, grid, 64))
    return result


def static_self_test() -> dict[str, Any]:
    checks = []

    def check(label: str, predicate: Any) -> None:
        if not bool(predicate):
            raise AssertionError(label)
        checks.append(label)

    check("26 unique exports and 12 APIs", len({c.export for c in all_cases()}) == 26 and len(LAYOUT) == 12)
    case = Case("ApplyAssignKernel", F64, None, "nonfinite", 37, 1)
    arrays = make_inputs(case)
    before = arrays["weights"].copy()
    masks = oracle_step(case, arrays)
    check("Assign rejects NaN/+Inf/-Inf exactly", arrays["weights"][:3].tobytes() == before[:3].tobytes() and np.all(masks["weights"][:3]))
    check("Assign copies finite double bits", arrays["weights"][3] == arrays["grads"][3])
    case = Case("ApplyFTMLKernel", F64, None, "regular", 37, 1)
    a = make_inputs(case)
    b = {key: value.copy() for key, value in a.items()}
    b["beta2"][0] = .123456789
    oracle_step(case, a)
    oracle_step(case, b)
    check("FTML beta2_ pointer has no effect", all(a[key].tobytes() == b[key].tobytes() for key in MUTABLE[case.api]))
    for dtype in (F32, F64):
        for compute in (F32, F64):
            case = Case("ApplyRMSPropV2Kernel", dtype, compute, "zero_gradient", 37, 1)
            a = make_inputs(case)
            before = {key: a[key].tobytes() for key in ("weights", "vs")}
            oracle_step(case, a)
            check(f"RMS zero-grad skip {dtype.name}/{compute.name}", all(a[key].tobytes() == before[key] for key in before))
    case = Case("ApplyFTRLKernel", F64, None, "nonfinite", 37, 1)
    a = make_inputs(case)
    before = {key: a[key].copy() for key in ("ns", "zs")}
    oracle_step(case, a)
    check("FTRL weights update despite rejected state", a["weights"][0] == np.float64(np.float32(a["const_bias"][0])) and all(a[key][0] == before[key][0] for key in before))
    for scenario in ("zero_denominator", "infinite_norm_uncapped", "nonfinite"):
        case = Case("ApplyRMSPropV2LambKernel2", F64, None, scenario, 37, 1, 1, 64)
        a = make_inputs(case)
        oracle_step(case, a)
        check("Lamb ratio fallback " + scenario, a["ratio_output"][0] == np.float64(np.float32(a["lr"][0])))
    case = Case("ApplyRMSPropV2LambKernel2", F64, None, "infinite_norm_capped", 37, 1, 1, 64)
    a = make_inputs(case)
    oracle_step(case, a)
    check("Lamb caps +Inf before finite rejection", a["ratio_output"][0] == np.float64(np.float32(np.float32(a["lr"][0]) * np.float32(a["lamb_max_ratio"][0]))))
    values = np.arange(1, 212, dtype=F64) / 8
    check("CUDA reduction includes strided tail", np.sum(norm_partials(values, 2, 64)) == np.sum(values * values))
    expected = np.asarray([1 + 2.0 ** -30, -.25 - 2.0 ** -31], dtype=F64)
    demoted = expected.astype(F32).astype(F64)
    limits = tolerance(Case("ApplyRMSPropV2Kernel", F64, F64, "precision_bits", 2, 1), "weights")
    check("Comparator detects float demotion", not compare(demoted, expected, limits)["passed"])
    check("Comparator rejects NaN replacing finite", not compare(np.asarray([np.nan]), np.asarray([1.]), limits)["passed"])
    check("Comparator distinguishes infinity signs", not compare(np.asarray([np.inf]), np.asarray([-np.inf]), limits)["passed"])
    check("Comparator distinguishes zero signs", not compare(np.asarray([-0.]), np.asarray([0.]), limits)["passed"])
    a, b = np.asarray([1.]), np.asarray([1. + 1e-14])
    check("Exact rejection masks override tolerance", not compare(a, b, limits, np.asarray([True]))["passed"])
    extreme = compare(np.asarray([np.finfo(F64).max]), np.asarray([-np.finfo(F64).max]), limits)
    check("Extreme error report remains valid JSON", bool(json.dumps(extreme, allow_nan=False)))

    class CpuBuffers:
        @staticmethod
        def download(tensor: np.ndarray, reference: np.ndarray) -> np.ndarray:
            return tensor.copy()

    case = Case("ApplyRMSPropV2Kernel", F64, F64, "zero_gradient", 2, 1)
    expected = make_inputs(case)
    tensors = {key: value.copy() for key, value in expected.items()}
    for key in ("weights", "vs"):
        tensors[key][:2] += 2e-14  # a previously tolerated calculation difference.
    before = {key: tensors[key].copy() for key in ("weights", "vs")}
    masks = {key: np.ones(2, dtype=bool) for key in before}
    result = inspect_outputs(CpuBuffers(), case, expected, tensors, masks, retention_before=before)
    check("Retention uses actual prelaunch bytes after tolerated drift", result["passed"])
    tensors["weights"][0] += 2e-14
    result = inspect_outputs(CpuBuffers(), case, expected, tensors, masks, retention_before=before)
    check("Retention catches small forbidden writes", result["outputs"]["weights"]["exact_retention_failures"] == 1 and not result["passed"])
    tensors["weights"] = before["weights"].copy()
    tensors["vs"][-1] += 1
    result = inspect_outputs(CpuBuffers(), case, expected, tensors, masks, retention_before=before)
    check("Output guard catches out-of-range writes", not result["guard_unchanged"] and not result["passed"])
    tensors["vs"] = before["vs"].copy()
    tensors["lr"][0] += 1
    result = inspect_outputs(CpuBuffers(), case, expected, tensors, masks, retention_before=before)
    check("Readonly inputs catch forbidden writes", not result["readonly_inputs_unchanged"] and not result["passed"])
    for case in all_cases():
        a = make_inputs(case)
        guards = {key: value[lengths(case)[key]:].tobytes() for key, value in a.items()}
        original = next((a[key][:case.count].copy() for key in ("grads", "update", "updates") if key in a and key not in MUTABLE[case.api]), None)
        for iteration in range(case.iterations):
            if original is not None:
                key = next(key for key in ("grads", "update", "updates") if key in a and key not in MUTABLE[case.api])
                a[key][:case.count] = next_gradient(case, original, iteration)
            oracle_step(case, a)
        check("Oracle preserves guards " + case.id, all(a[key][lengths(case)[key]:].tobytes() == guard for key, guard in guards.items()))
    return {"status": "PASS", "checks": len(checks), "check_names": checks, "npu_executed": False, "oracle_type": ORACLE_TYPE}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_report(library: Path, device: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    coverage = {}
    for api in LAYOUT:
        rows = [r for r in records if r["api"] == api]
        coverage[api] = {"exports": sorted({r["export"] for r in rows}), "cases": len(rows),
                         "scenarios": sorted({r["scenario"] for r in rows}),
                         "statuses": {s: sum(r["status"] == s for r in rows) for s in ("PASS", "FAIL", "ERROR", "UNDETERMINED")},
                         "source_files": [{"path": str(Path("golden/optimizer") / name), "sha256": sha256(REPO / "golden/optimizer" / name)} for name in SOURCES[api]]}
    statuses = [r["status"] for r in records]
    overall = "PASS" if statuses and all(s == "PASS" for s in statuses) else ("UNDETERMINED" if statuses and all(s == "UNDETERMINED" for s in statuses) else "FAIL")
    return {"schema": "helios_dense_verification_v1", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": overall, "oracle_type": ORACLE_TYPE, "cuda_oracle_executed": False,
            "library": str(library.resolve()), "library_sha256": sha256(library) if library.is_file() else None,
            "device": device, "transport": "torch uint8 payloads preserving original float/double/bool memory bytes",
            "expected_api_count": 12, "expected_export_count": 26,
            "tested_export_count": len({r["export"] for r in records if r["status"] != "UNDETERMINED"}),
            "coverage": coverage, "records": records,
            "assumptions_and_limits": [
                "Independent NumPy CPU formulas are the oracle; original CUDA was not built or executed.",
                "Original Erdos optimizer/config headers are absent. Standalone float control-field and float lr contracts are explicit assumptions, not inferred original SDK ABI validation.",
                "NumPy operations round at every original typed intermediate. FMA contraction is covered only by the stated fixed tolerances, which are never increased automatically.",
                "Every finite element must pass; NaN/+Inf/-Inf categories and signed zeros must agree; rejected states, readonly buffers, and tail guards require exact bytes.",
                "Lamb uses complete 32-lane warps. Original CUDA shfl_down behavior for partially populated warps is undefined and is deliberately excluded.",
                "Lamb1 rejected update slots are explicitly initialized to .375. The original wrapper cudaMalloc buffer was uninitialized on rejected entries, so that wrapper-level undefined value is not an oracle.",
                "The three Lamb exports are additionally chained through shared NPU buffers; each stage is compared before continuing.",
                "Tests verify standalone C exports. TensorFlow/Erdos SDK integration, performance, and nan-log text are outside this correctness run.",
            ]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--library", type=Path, default=REPO / "src/build/libhelios_dense.so")
    parser.add_argument("--device", default="npu:0", help="logical NPU device, e.g. npu:0 or 0")
    parser.add_argument("--report", type=Path, default=REPO / "src/build/dense_verification.json")
    parser.add_argument("--self-test", action="store_true", help="only check CPU oracle and comparison logic; never load NPU")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(static_self_test(), indent=2))
        return 0
    cases = all_cases()
    records = []
    try:
        runtime = NpuLibrary(args.library, args.device)
    except Exception as error:
        records = [{**metadata(c), "status": "UNDETERMINED", "steps": [], "error": f"{type(error).__name__}: {error}"} for c in cases]
        report = make_report(args.library, args.device, records)
        report["environment_error"] = traceback.format_exc()
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"UNDETERMINED: {type(error).__name__}: {error}; report={args.report}", file=sys.stderr)
        return 2
    for case in cases:
        record = run_case(runtime, case)
        records.append(record)
        print(f"{record['status']} {case.id}", flush=True)
    for dtype in (F32, F64):
        for scenario, count, iterations in (("chain_regular", 2111, 3), ("chain_zero_gradient", 37, 3), ("chain_nonfinite", 257, 2)):
            chain = run_chain(runtime, dtype, scenario, count, iterations)
            records.extend(chain)
            for record in chain:
                print(f"{record['status']} {record['chain']} {record['api']}", flush=True)
    report = make_report(args.library, args.device, records)
    report["runtime_synchronizations"] = runtime.synchronizations
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{report['status']}: 12 APIs, {report['tested_export_count']}/26 exports, {len(records)} cases; report={args.report}")
    return 0 if report["status"] == "PASS" and report["tested_export_count"] == 26 else 1


if __name__ == "__main__":
    raise SystemExit(main())
