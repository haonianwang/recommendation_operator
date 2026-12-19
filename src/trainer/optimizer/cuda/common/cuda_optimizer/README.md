# Sparse optimizer Ascend C port

This directory builds the 12 archived CUDA optimizer implementations for
Ascend 950PR / DAV_3510 with CANN 9.3.0 pure SIMT. The original `CUDAImpl`
class names and `init_functor`, `get_functor`, `opt_ctx_functor` template
signatures are retained in `../../impl/*/*.h`; `OptContext` retains the fields
and ordering from `golden/`.

`cuda_optimizer.h` provides `AscendOptimizer` for the standalone kernel tests
and the shared embedding adapter. With `HELIOS_WITH_ERDOS=1`, it instead loads
`cuda_optimizer_sdk.h`, preserving the original five-parameter
`CudaOptimizer<DerivedOptT, CustomConfigT, OptStoreT, OptHostImplT,
OptDeviceImplT>` and its host/device methods. Host allocation and copies use
ACL. Real Erdos `CommonOptimizer`, configuration and HessianSketcher headers
remain external dependencies. This repository does not contain that SDK;
the external SDK branch has not been compiled or ABI validated.

`standalone_config.h` and `StandaloneOptimizerConfig` are explicitly test
configuration types, not reconstructed Erdos ABI definitions. Fixed and
random initialization use the original formulas. Positive `init_factor`
consumes a uniform draw followed by a normal draw from `curand_compat.h`;
the default result is `init_factor * (uniform - 0.5f)`. Uniform and normal
initialization honor `init_config`.

Build from a CANN environment:

```bash
bash src/trainer/optimizer/cuda/common/cuda_optimizer/build.sh
```

The default output is `src/build/libhelios_sparse.so`. The command
uses `-cce-enable-puresimt --npu-arch=dav-3510 -O2 -ffp-contract=off`; no hidden
compiler flags are required. Compiler scratch files are created below
`/tmp/helios_ascendc_work/sparse/` and removed by the script.

The supported optimizer storage/gradient lane is FP32, matching the original
embedding optimizer instantiations. Generic template parameters remain in
the source API; this port does not claim that unsupported double, half or
bfloat16 optimizer instantiations work. RMSPropV2 retains its original double
intermediate operations through software IEEE754 binary64; the storage
rounding boundaries remain FP32.

`sparse_optimizers.h` is the C test ABI and `exports.json` lists all kind IDs,
state layouts and 36 named launch wrappers. Three generic dispatch functions
and `helios_sparse_config_size` make 40 exported functions in total. Host
configuration pointers are dereferenced before launch. Other pointers are
device addresses. A named wrapper uses the same argument order as its generic
counterpart after the `kind` argument.

| Kind | Name | State layout |
| --- | --- | --- |
| 0 | adacount | n: rows x 1 |
| 1 | adacount_group_lasso | n: rows x 1, z: rows x dim |
| 2 | adagrad | n: rows x dim |
| 3 | adamw | m, v: rows x dim; step: rows x 1 |
| 4 | adanorm | n: rows x 1 |
| 5 | assign | none |
| 6 | ftrl | n, z: rows x dim |
| 7 | ftrl_group_lasso | n, z: rows x dim |
| 8 | ftrl_vec | n, z: rows x dim |
| 9 | moving_average | none |
| 10 | rmsprop_v2 | v: rows x dim |
| 11 | sgd | none |

C wrappers support `1 <= dim <= 1024`. Full 32-lane warps are used with
zero padding, and padded lanes do not commit data or flags. AdaNorm uses
exactly `dim` threads and normal GM pointers. Its mini batches are launched
sequentially on the same stream to avoid a BiSheng instruction selection
failure for the combined loop. Non-AdaNorm mini batches execute sequentially
inside the row kernel. `update_by_avg` mutates the original input gradient,
as the archived optimizer did. Average gradient division uses software binary64 division followed by FP32
rounding, preserving the RN result and the original in-place mutation. Updates
only set the caller-owned per-row
flag to 1; they never reset it. AdaCount's shared count commit is controlled
by the first column's local nonfinite flag, while any active column may set
the exported row flag.

Device tensor accesses use a separate `device_access::load/store` function.
Its UB and local/private branches use plain pointer access; its GM branch uses the native
`asc_ldcg/asc_stcg` intrinsics. Keeping this function out of line prevents
BiSheng from losing the pointer address space when a state pointer is read
from a local pointer array. Configuration pointer fields and snapshots use native GM loads of their typed
members; metadata references use the generic helper and packed parameter
booleans use aligned word extraction.
A `__gm__` cast alone does not select GM instructions in pure SIMT.

For the group reductions, `OrderedArrayReduce` repeats the original CUDA
32-lane reduction tree and the original sequential per-warp accumulation in
each SIMT lane. It avoids a compiler crash when multiple shared reductions
are inlined. This fallback performs extra reads; no performance parity claim
is made. Zero padding defines the logical sum for partial dimensions; it is
not evidence about CUDA's unspecified inactive-source shuffle values.

Build verification: all 12 FP32 optimizer kernels compile, and `nm` reports
40/40 C exports. The existing separate AdaCount C ABI, source, build script
and verified binary are preserved; its build was checked in a separate
temporary output directory. Numerical NPU validation is managed centrally
by `src/tests/verify_sparse.py`. The final central run passed 209/209 cases,
with 0 failed, 0 errors and 0 not-run, covering all 36 named APIs. The report
is `src/build/sparse_verification.json`; its frozen library is
`src/build/libhelios_sparse.so`.
