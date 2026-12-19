# Embedding SIMT address access

Target: DAV_3510, CANN 9.3.0, `-cce-enable-puresimt`, `-O2`, `-ffp-contract=off`.

The nine `k_*` typed argument lists and template parameters are retained.
The NPU metadata type `ChunkStoreNPUMeta` uses the original field layout. External SDK mode still uses the
real Erdos headers; standalone verification types do not establish that SDK ABI.

## Rules used by this port

- Pointer fields in GM objects require explicit GM loads. The optimizer's
  `config_` and `opt_state_` pointers are read as 64-bit values with `asc_ldcg`.
- Config scalar fields, loss-aware flags, chunk pointer tables and embedding
  timestamp fields use `asc_ldcg` / `asc_stcg` for GM access. Packed bool fields
  must not become unaligned UB byte loads.
- References to kernel metadata, slice metadata, update parameters and local
  optimizer state can reach GM, UB or private memory. The common
  `device_access::load/store` keeps a generic `noinline` call boundary:
  `__isUbuf(p) || __isLocal(p)` selects raw access; the remaining path uses
  explicit GM intrinsics.
- Inlining the mixed access helper lets BiSheng propagate a known UB pointer
  into a GM intrinsic and reject a pointer address-space cast. A cast using
  `__gm__` alone is insufficient: pure SIMT expands it to a device attribute.
- Config copying uses typed fields. Update parameter bools are extracted from
  aligned words, preserving the original packed structure layout.

## Runtime evidence

The first correction compiled successfully but failed at the first
`k_read_embedding` after 18 checks: error `507035`, device error `340`,
`The address for VEC to access UB is not aligned.` The reported PC offset
`0x294` (`0x12004d209dd4` to `0x12004d20a068`) was immediately after
the scalar wrapper's `END`; it did not identify the faulting instruction inside
`VF_SIMT`. The reported cores were 0, 36 and 37.

The corrected metadata access and common adapter passed the complete central
NPU run: **74 checks, all 9 APIs, AdaCount and SGD**. Coverage includes CSR
positions, repeated FIDs, filtered/banned rows, strided rows, timestamps,
aggregate and mini-batch updates, average gradients, NaN skip, TF32 packed bytes
and preserved final float bits, plus original NVIDIA RNG state checks.

Original validated candidate SHA256 (before the naming update):
`f72ef078d090041cade48bf988f473f0e1c317b058e7f51d36c13bf087e93ee8`.
Report: `src/build/embedding_verification.json`.
The validated RNG header also retains integer/uniform streams and integer RNG
state behavior. XORWOW `v[5]` and `d` use the separately verified volatile
correction.
