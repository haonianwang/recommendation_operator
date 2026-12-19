#!/usr/bin/env bash
set -euo pipefail
src_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_src=$(cd -- "$src_dir/../../../../.." && pwd)
cann_root=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}
compiler=${BISHENG:-"$cann_root/$(uname -m)-linux/ccec_compiler/bin/bisheng"}
build_dir=${1:-"$repo_src/build"}
mkdir -p -- "$build_dir" /tmp/helios_ascendc_work/sparse
work=$(mktemp -d /tmp/helios_ascendc_work/sparse/compile.XXXXXX)
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work"
"$compiler" -x asc -cce-enable-puresimt --npu-arch=dav-3510 -std=c++17 -O2 -ffp-contract=off -fPIC -shared \
  -I"$repo_src" -I"$repo_src/include" -I"$cann_root/include" -I"$cann_root/include/ascendc" \
  -L"$cann_root/lib64" -Wl,-rpath,"$cann_root/lib64" \
  "$src_dir/sparse_optimizers.asc" -lascendcl -lruntime -o "$build_dir/libhelios_sparse.so"
echo "$build_dir/libhelios_sparse.so"
