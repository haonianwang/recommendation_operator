#!/usr/bin/env bash
set -euo pipefail

src_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cann_root=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}
build_dir=${1:-"${src_dir}/build"}
compiler=${BISHENG:-"${cann_root}/$(uname -m)-linux/ccec_compiler/bin/bisheng"}

if [[ ! -x "$compiler" ]]; then
    echo "Missing bisheng compiler: $compiler" >&2
    exit 1
fi
mkdir -p -- "$build_dir"
work_root=/tmp/adacount_ascendc_work
mkdir -p -- "$work_root"
compiler_work=$(mktemp -d "${work_root}/compile.XXXXXX")
trap 'rm -rf -- "$compiler_work"; rmdir -- "$work_root" 2>/dev/null || true' EXIT
export TMPDIR="$compiler_work"

"$compiler" -x asc --npu-arch=dav-3510 -O2 -std=c++17 -fPIC -shared \
    -ffp-contract=off --cce-auto-sync=on \
    -I"${cann_root}/asc/include" -I"${cann_root}/asc/include/interface" \
    -I"${cann_root}/asc/impl" -I"${cann_root}/include" \
    -L"${cann_root}/lib64" -Wl,-rpath,"${cann_root}/lib64" \
    "$src_dir/adacount.asc" -lascendc_runtime -lascendcl -lruntime \
    -o "$build_dir/libhelios_adacount.so"

echo "$build_dir/libhelios_adacount.so"
