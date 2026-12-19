# Original warp reduction compiler reproduction

`original_warp_source.tar.gz` contains the optimizer source variant that
compiled with the repeated per-lane ordered reduction fallback, but crashed
when the original CUDA warp/shared reduction helpers were restored. Only
Ascend C source and headers are included; no binaries or temporary caches
are bundled. `original_warp_compiler.log` is the captured failure.

The saved archive was extracted and compiled again; it reproduced the same
AdaCountGroupLasso instruction selection failure. Core dumps were disabled
for that confirmation run.

The failure occurs in BiSheng CANN 9.3.0 with `-O2 -ffp-contract=off` for
DAV_3510, in `HiTPE DAG->DAG Pattern Instruction Selection` on the
AdaCountGroupLasso update kernel. The deployed optimizer uses the validated
ordered tree fallback and the separate GM/UB device access helper.

To reproduce in the `whn_compile` container, extract into a temporary task
folder and use the repository's existing shared headers and SoftFloat sources:

```bash
repo_src=/data02/whn/train/helios-master-14be7a3932ca91320b5c88f3f61b997cacd69005/src
repro_work=/tmp/helios_ascendc_work/sparse_warp_repro
mkdir -p "$repro_work"
tar -xzf "$repo_src/build/sparse/compact/original_warp_source.tar.gz" -C "$repro_work"
export TMPDIR="$repro_work"
ulimit -c 0
/usr/local/Ascend/cann/bin/bisheng -x asc -cce-enable-puresimt \
  --npu-arch=dav-3510 -std=c++17 -O2 -ffp-contract=off -fPIC -shared \
  -I"$repo_src" -I"$repo_src/include" \
  "$repro_work/common/cuda_optimizer/sparse_optimizers.asc" \
  -L/usr/local/Ascend/cann/lib64 -lascendcl -lruntime \
  -o "$repro_work/original_warp.so"
```

The source bundle intentionally references the repository's `helios/compat.h`,
`helios/curand_compat.h`, `helios/fp64.h` and SoftFloat implementation. Their
SHA256 values are recorded in `dependencies.sha256`. LLVM IR is not included:
this CANN compiler rejected `-emit-llvm` in both the ASC driver and its cc1
invocation. No successful IR extraction is claimed.

Remove the temporary reproduction folder after use. The original failed
variant is for compiler diagnosis, not NPU execution or numerical validation.
