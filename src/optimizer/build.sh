#!/usr/bin/env bash
set -euo pipefail
task_repo=$(cd "$(dirname "$0")/../.." && pwd)
task_container=${HELIOS_BUILD_CONTAINER:-whn_compile}
docker exec "$task_container" bash -lc '
  set -euo pipefail
  task_repo=$1
  mkdir -p "$task_repo/src/build"
  bisheng -x asc -cce-enable-puresimt --npu-arch=dav-3510 \
    -O2 -ffp-contract=off -std=c++17 -fPIC -shared \
    -I"$task_repo/src" -I"$task_repo/src/include" \
    "$task_repo/src/optimizer/module.asc" \
    -o "$task_repo/src/build/libhelios_dense.so"
' bash "$task_repo"
