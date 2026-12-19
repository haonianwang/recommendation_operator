"""Run the real Ascend C kernel against an independent FP32 CPU oracle."""

import argparse
import ctypes
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch_npu  # noqa: F401


def reference(weights, grads, state, lr, batchsize, init, clip, decay, ignore):
    lr, init, clip, decay = map(np.float32, (lr, init, clip, decay))
    result = weights.copy()
    counts = state.copy()
    flags = np.zeros(len(state), dtype=np.int32)
    rejected = np.zeros(weights.shape, dtype=bool)
    with np.errstate(all="ignore"):
        for row in range(len(state)):
            n = np.float32(init) if state[row] < 0 else state[row]
            new_n = np.float32(n + np.float32(batchsize))
            if clip > 0 and new_n > np.float32(clip):
                new_n = np.float32(clip)
            eta = np.float32(np.float32(lr) / np.sqrt(new_n))
            for col in range(weights.shape[1]):
                w = weights[row, col]
                g = grads[row, col]
                d = np.float32(0 if ignore and g == 0 else decay)
                dx = np.float32(g + np.float32(d * w))
                candidate = np.float32(w - np.float32(eta * dx))
                if np.isfinite(candidate):
                    result[row, col] = candidate
                    if col == 0:
                        counts[row] = new_n
                else:
                    flags[row] = 1
                    rejected[row, col] = True
    return result, counts, flags, rejected


class Runner:
    def __init__(self, library, device):
        torch.npu.set_device(device)
        self.device = f"npu:{device}"
        self.stream = torch.npu.current_stream(device)
        self.library = ctypes.CDLL(str(Path(library).resolve()))
        self.update = self.library.helios_adacount
        self.update.argtypes = [ctypes.c_void_p] * 5 + [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_uint64,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_uint32,
        ]
        self.update.restype = ctypes.c_int
        self.init = self.library.helios_adacount_init
        self.init.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                              ctypes.c_uint32, ctypes.c_float]
        self.init.restype = ctypes.c_int
        self.tests = 0
        self.max_abs_error = 0.0
        self.results = []
        self.library_path = Path(library).resolve()

    def run(self, name, weights, grads, state, *, lr=0.01, batchsize=4,
            init=2.0, clip=0.0, decay=0.1, ignore=False, steps=1):
        weights = np.asarray(weights, dtype=np.float32)
        grads = np.asarray(grads, dtype=np.float32)
        state = np.asarray(state, dtype=np.float32)
        rows, dim = weights.shape
        # Guard both sides, including non-aligned GM row starts and tails.
        sentinel = 12345.0
        w_storage = torch.full((weights.size + 2,), sentinel, dtype=torch.float32,
                               device=self.device)
        w = w_storage[1:-1].view(rows, dim)
        w.copy_(torch.from_numpy(weights))
        g_storage = torch.full((grads.size + 2,), sentinel, dtype=torch.float32,
                               device=self.device)
        g = g_storage[1:-1].view(rows, dim)
        g.copy_(torch.from_numpy(grads))
        n_storage = torch.full((rows + 2,), sentinel, dtype=torch.float32,
                               device=self.device)
        n = n_storage[1:-1]
        n.copy_(torch.from_numpy(state))
        f_storage = torch.full((rows + 2,), -777, dtype=torch.int32,
                               device=self.device)
        f = f_storage[1:-1]
        expected_w, expected_n = weights.copy(), state.copy()
        case_max_error = 0.0
        for step in range(steps):
            expected_w, expected_n, expected_f, rejected = reference(
                expected_w, grads, expected_n, lr, batchsize, init, clip,
                decay, ignore,
            )
            # ctypes launches directly on the ACL stream, outside torch_npu's
            # task queue. Finish queued tensor copies and preceding checks first.
            self.stream.synchronize()
            status = self.update(self.stream.npu_stream, w.data_ptr(), g.data_ptr(),
                                 n.data_ptr(), f.data_ptr(), rows, dim, lr,
                                 batchsize, init, clip, decay, int(ignore))
            if status != 0:
                raise AssertionError(f"{name}: launch status={status}")
            self.stream.synchronize()
            actual_w = w.cpu().numpy()
            actual_n = n.cpu().numpy()
            actual_f = f.cpu().numpy()
            label = f"{name} step={step + 1}"
            np.testing.assert_allclose(actual_w, expected_w, rtol=1e-5, atol=1e-6,
                                       equal_nan=True, err_msg=label + ": weights")
            # Rejected candidates must preserve old bits, including signed zero
            # and NaN payloads. Counts are also checked bit-for-bit at every step.
            np.testing.assert_array_equal(actual_w[rejected].view(np.uint32),
                                          expected_w[rejected].view(np.uint32),
                                          err_msg=label + ": rejected weight bits")
            np.testing.assert_array_equal(actual_n.view(np.uint32),
                                          expected_n.view(np.uint32),
                                          err_msg=label + ": count bits")
            np.testing.assert_array_equal(actual_f, expected_f,
                                          err_msg=label + ": flags")
            finite = np.isfinite(expected_w)
            if finite.any():
                error = float(np.max(np.abs(actual_w[finite] - expected_w[finite])))
                case_max_error = max(case_max_error, error)
                self.max_abs_error = max(self.max_abs_error, error)
        assert w_storage[0].item() == sentinel and w_storage[-1].item() == sentinel
        assert n_storage[0].item() == sentinel and n_storage[-1].item() == sentinel
        assert f_storage[0].item() == -777 and f_storage[-1].item() == -777
        assert g_storage[0].item() == sentinel and g_storage[-1].item() == sentinel
        np.testing.assert_array_equal(g.cpu().numpy().view(np.uint32),
                                      grads.view(np.uint32),
                                      err_msg=name + ": read-only gradients")
        self.tests += 1
        self.results.append({"name": name, "rows": rows, "dim": dim,
                             "steps": steps, "max_abs_error": case_max_error,
                             "status": "passed"})
        print(f"PASS {name}: rows={rows}, dim={dim}, steps={steps}", flush=True)

    def check_init_and_arguments(self):
        for rows in [1, 3, 33, 129]:
            n = torch.full((rows + 2,), -123.0, device=self.device)
            self.stream.synchronize()
            status = self.init(self.stream.npu_stream, n[1:-1].data_ptr(), rows, 7.5)
            assert status == 0
            self.stream.synchronize()
            assert torch.all(n[1:-1] == 7.5).item()
            assert n[0].item() == -123.0 and n[-1].item() == -123.0
            self.tests += 1
            self.results.append({"name": f"init_{rows}", "status": "passed"})
            print(f"PASS init_{rows}", flush=True)
        assert self.update(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) == 0
        assert self.init(0, 0, 0, 0) == 0
        assert self.init(0, 0, 1, 0) == -1
        x = torch.ones(1024, device=self.device)
        f = torch.zeros(1, dtype=torch.int32, device=self.device)
        for dim, ignore in [(0, 0), (1025, 0), (1, 2)]:
            assert self.update(self.stream.npu_stream, x.data_ptr(), x.data_ptr(),
                               x.data_ptr(), f.data_ptr(), 1, dim, 0.1, 1,
                               1.0, 0.0, 0.0, ignore) == -1
        for missing in range(4):
            pointers = [x.data_ptr(), x.data_ptr(), x.data_ptr(), f.data_ptr()]
            pointers[missing] = 0
            assert self.update(self.stream.npu_stream, *pointers, 1, 1, 0.1,
                               1, 1.0, 0.0, 0.0, 0) == -1
        self.tests += 1
        self.results.append({"name": "host_arguments", "status": "passed"})
        print("PASS host_arguments", flush=True)

    def write_report(self, path):
        report = {
            "timestamp": datetime.now().astimezone().isoformat(),
            "status": "passed", "passed": self.tests,
            "max_abs_error": self.max_abs_error,
            "rtol": 1e-5, "atol": 1e-6,
            "reference": "independent NumPy FP32 oracle",
            "device": self.device,
            "device_name": torch.npu.get_device_name(self.device),
            "torch": torch.__version__, "torch_npu": torch_npu.__version__,
            "numpy": np.__version__,
            "library": str(self.library_path),
            "library_sha256": hashlib.sha256(self.library_path.read_bytes()).hexdigest(),
            "source_sha256": {
                name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in ("adacount.asc", "adacount.h", "build.sh", "verify.py")
            },
            "cases": self.results,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True)
    parser.add_argument("--device", type=int, default=0,
                        help="Logical NPU index after ASCEND_RT_VISIBLE_DEVICES")
    parser.add_argument("--report", help="Optional JSON verification evidence file")
    args = parser.parse_args()
    runner = Runner(args.library, args.device)
    rng = np.random.default_rng(20261218)
    for rows, dim in [(1, 1), (3, 7), (2, 63), (2, 64), (3, 65), (4, 127),
                      (2, 128), (5, 129), (33, 257), (65, 1023), (64, 1024)]:
        runner.run(f"shape_{rows}_{dim}", rng.normal(size=(rows, dim)),
                   rng.normal(size=(rows, dim)), np.arange(rows) + 1.0)
    w = rng.normal(size=(3, 65)).astype(np.float32)
    g = rng.normal(size=(3, 65)).astype(np.float32)
    runner.run("negative_count", w, g, [-1, -2, -3], init=9.0)
    runner.run("clip_count", w, g, [1, 8, 100], clip=6.0)
    runner.run("negative_clip_disabled", w, g, [1, 8, 100], clip=-1.0)
    runner.run("zero_grad_decay", w, np.zeros_like(g), [1, 2, 3])
    runner.run("zero_grad_no_decay", w, np.zeros_like(g), [1, 2, 3], ignore=True)
    g[:, ::2] = 0
    runner.run("mixed_zero_grad", w, g, [1, 2, 3], ignore=True)
    runner.run("zero_batch", w, g, [1, 2, 3], batchsize=0)
    runner.run("float_count_2pow24", w, g, [2**24] * 3, batchsize=1)
    runner.run("zero_denominator", w, g, [0, 0, 0], batchsize=0)
    runner.run("nonfinite_count", w, g, [np.nan, np.inf, -np.inf])
    bad_g = np.ones((4, 65), dtype=np.float32)
    bad_g[0, 0] = np.nan
    bad_g[1, 1] = np.inf
    bad_g[2, 64] = -np.inf
    bad_g[3, 0] = np.inf
    runner.run("nonfinite_first_middle_tail", np.ones_like(bad_g), bad_g,
               [1, 2, 3, 4])
    bad_w = np.ones((3, 65), dtype=np.float32)
    bad_w[0, 0], bad_w[1, 64], bad_w[2, 2] = np.inf, np.nan, -np.inf
    runner.run("nonfinite_weights_zero_grad", bad_w, np.zeros_like(bad_w),
               [1, 2, 3], ignore=True)
    runner.run("overflow_candidate", [[1, 1], [1, 1]],
               [[np.finfo(np.float32).max, 1], [1, np.finfo(np.float32).max]],
               [1, 1], lr=10.0, batchsize=0)
    runner.run("sequential_steps", w, g, [1, 2, 3], steps=5)
    runner.run("clip_underflow_to_zero", w, g, [1, 2, 3], clip=1e-50)
    runner.run("negative_count_first_rejected", [[1, 2], [1, 2]],
               [[np.nan, 1], [1, np.inf]], [-1, -2], init=3.0)
    special_w = np.array([0x7FC12345, 0x80000000, 0x00000000, 0xFFC54321],
                         dtype=np.uint32).view(np.float32).reshape(1, 4)
    runner.run("preserve_nan_payload_and_signed_zero", special_w,
               np.full((1, 4), np.nan, dtype=np.float32), [1])
    runner.run("uint64_batch_max", w, g, [1, 2, 3], batchsize=2**64 - 1)
    runner.run("zero_lr", w, g, [1, 2, 3], lr=0.0)
    runner.run("negative_lr", w, g, [1, 2, 3], lr=-0.01)
    runner.run("nan_clip_disabled", w, g, [1, 2, 3], clip=np.nan)
    runner.run("nan_decay", w, g, [1, 2, 3], decay=np.nan, ignore=True)
    runner.run("finite_fp32_max", [[np.finfo(np.float32).max]], [[0]], [1],
               decay=0.0)
    runner.run("signed_zero_count", [[1], [1]], [[np.nan], [1]], [-0.0, 0.0],
               batchsize=0)
    runner.run("many_rows_repeated", rng.normal(size=(1025, 65)),
               rng.normal(size=(1025, 65)), np.arange(1025) + 1.0, steps=3)
    runner.check_init_and_arguments()
    if args.report:
        runner.write_report(args.report)
    print(f"RESULT: {runner.tests} passed; max_abs_error={runner.max_abs_error:.9g}",
          flush=True)


if __name__ == "__main__":
    main()
