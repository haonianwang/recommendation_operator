# Common adapter compilation evidence

The two small Ascend C probes compile `AscendOptimizer` with the AdaCount and
SGD configurations. `config_probe.asc` covers pointer fields, typed config
snapshots, `get` and `real_lr`; `update_probe.asc` also covers generic metadata
and parameter snapshots, including aligned word extraction of packed booleans.
Both compiled successfully with CANN 9.3.0 / DAV_3510 / pure SIMT,
`-O2 -ffp-contract=off`. They were not executed on NPU and are compile-only
probes, not production test entry points.

The common implementation is:

- `src/trainer/optimizer/cuda/common/cuda_optimizer/cuda_optimizer.h`
- `src/trainer/optimizer/cuda/common/cuda_optimizer_impl/device_access.h`

The configuration pointer itself and its fields are loaded through GM
intrinsics. Get avoids constructing a packed local config. Metadata references
use a separate generic helper that handles GM, UB and local/private storage.
Packed parameter booleans are extracted from an aligned containing uint32.

The complete embedding module was separately tested by the main thread:
74/74 checks passed, covering the nine embedding APIs and the SGD variant.
See `src/build/embedding_verification.json` for the central result; these two
probes do not replace that execution evidence. The frozen sparse C library
was unchanged and retained its 209/209 central validation result.
