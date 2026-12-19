#!/usr/bin/env bash
set -euo pipefail

src_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cann_root=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}
compiler=${BISHENG:-"$cann_root/$(uname -m)-linux/ccec_compiler/bin/bisheng"}
build_dir=${1:-"$src_dir/build"}
mkdir -p -- "$build_dir"
mkdir -p /tmp/helios_ascendc_work
task_tmp=$(mktemp -d /tmp/helios_ascendc_work/build.XXXXXX)
candidate_libraries=()
cleanup() {
    rm -rf -- "$task_tmp"
    for candidate in "${candidate_libraries[@]}"; do rm -f -- "$candidate"; done
}
trap cleanup EXIT
export TMPDIR="$task_tmp"

flags=(-x asc -cce-enable-puresimt --npu-arch=dav-3510 -O2 -std=c++17
       -ffp-contract=off -fPIC -shared
       -I"$src_dir/include" -I"$src_dir"
       -I"$cann_root/asc/include" -I"$cann_root/asc/impl" -I"$cann_root/include"
       -L"$cann_root/lib64" -Wl,-rpath,"$cann_root/lib64")

if [[ -n ${ERDOS_INCLUDE_DIR:-} ]]; then
    flags+=(-DHELIOS_WITH_ERDOS=1 -I"$ERDOS_INCLUDE_DIR")
fi
if [[ -n ${TENSORFLOW_INCLUDE_DIR:-} ]]; then
    flags+=(-DHELIOS_WITH_TENSORFLOW=1 -I"$TENSORFLOW_INCLUDE_DIR")
fi

build_module() {
    local name=$1 source=$2
    [[ -f "$src_dir/$source" ]] || {
        echo "Missing module source: $source" >&2
        return 1
    }
    local candidate
    candidate=$(mktemp "$build_dir/.helios_${name}.XXXXXX.so")
    candidate_libraries+=("$candidate")
    "$compiler" "${flags[@]}" "$src_dir/$source" \
        -lascendc_runtime -lascendcl -lruntime \
        -o "$candidate"
    # Publish a complete library atomically, so an existing process can keep
    # its loaded inode while another build runs.
    mv -f -- "$candidate" "$build_dir/libhelios_${name}.so"
}

# Each module contains the original named template kernels and supplemental
# C launch functions used by standalone tests. External framework builds use
# their real SDK headers rather than the standalone verification types.
build_module comm trainer/ops/comm/comm_launch.asc
build_module dense optimizer/module.asc
build_module sparse trainer/optimizer/cuda/common/cuda_optimizer/sparse_optimizers.asc
build_module embedding trainer/embedding/module.asc

echo "Built Helios Ascend C libraries in $build_dir"
