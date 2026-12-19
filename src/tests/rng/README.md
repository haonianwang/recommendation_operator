# cuRAND compatibility verification

`src/include/helios/curand_compat.h` preserves the XORWOW and Philox4x32-10
state layouts and `curand_init`, `curand`, `curand_uniform`, `curand_normal`,
`skipahead`, and `skipahead_sequence` overloads used by Helios.

| State | Size / alignment | Subsequence length |
|---|---|---|
| Default `curandState` / `curandState_t` (XORWOW) | 48 / 8 bytes | 2^67 draws |
| `curandStatePhilox4_32_10_t` | 64 / 16 bytes | 2^66 draws |

The final implementation reads and writes XORWOW's five recurrence fields and
Weyl field through volatile pointers. This prevents their scalarization across
SIMT integer/uniform/normal phases. The ABI, arithmetic recurrence, initialization,
stream spacing, float conversion, native Box-Muller math, and normal cache
behavior are unchanged. A volatile candidate passes the device test that fails
with ordinary field access. The precise backend cause has not been established;
these results do not establish that native math functions are generally inaccurate.

The original failed native probe had exact integer and uniform outputs but
normal error up to 0.00572056. Direct intermediate diagnostics had errors around
1e-7, and replacing only `sincosf` with separate `sinf`/`cosf` did not fix the
probe. Software math and volatile-state candidates both passed; the smaller
volatile-state change was selected. Temporary candidate implementations were
removed after this choice.

The XORWOW jump implementation independently derives a degree-160 polynomial
from Marsaglia's recurrence. All 128 jump constants were checked against all
32 original NVIDIA offset matrices and all 32 subsequence matrices, using each
of the 160 input basis vectors: **10,240 exact comparisons**. No NVIDIA matrix
table is retained in the repository.

The original NVIDIA headers used for verification are in container
`wyj_pta_1116_ta_1116_cann_9.3.0`, at
`/usr/local/lib/python3.11/dist-packages/tensorflow/include/third_party/gpus/cuda/include/`.
The host equivalent is
`/data00/docker/overlay2/1727123ec60ff37fed6c90efaefe217f271c97f0b4886bf719c59856373f2d53/merged/usr/local/lib/python3.11/dist-packages/tensorflow/include/third_party/gpus/cuda/include/`.
`reference.cpp` includes the unmodified `curand_kernel.h`, rather than providing
another implementation of the reference generator.

| Original header | SHA256 |
|---|---|
| curand_kernel.h | 4a37c07a1d77c9b5c8c627a4720733cee6b4da4200a844e8a49291858bc26adf |
| curand_philox4x32_x.h | 4f6d483fe45d837fed49553d25ee1d2cabb012a138a2f7f08bbaf584e63dd83c |
| curand_precalc.h | 23a3597604f8d9f326f6a482b4ffab94e02ab7866caa06a5d1a8e4b5c3e611a9 |

Rebuild with an existing, licensed NVIDIA include directory:

```bash
python3 src/tests/rng/build.py --cuda-include /path/to/original/cuda/include
python3 src/tests/rng/verify.py --reference /tmp/helios_ascendc_work/libhelios_rng_reference.so --compatibility /tmp/helios_ascendc_work/libhelios_rng_compatibility.so --output src/build/rng_host_verification.json
python3 src/tests/rng/verify_jump_polynomials.py --precalc /path/to/original/cuda/include/curand_precalc.h
```

The C FFI exports `helios_reference_{xorwow,philox}_{size,init,next,uniform,normal}`
and corresponding `helios_compat_*` functions. `init` takes
`(uint64_t seed, uint64_t subsequence, uint64_t offset, void* state)`.
Allocate states with 16-byte alignment. XORWOW bytes 36..39 are padding and are
not initialized by either API; host verification zeros both allocations first.

Final-source host checks on 2026-12-18, GCC `-O2 -ffp-contract=off`:

| Generator | Initial / final integer states | Integer draws | Uniform draws | Normal draws / final caches |
|---|---:|---:|---:|---:|
| XORWOW | 790 / 790 exact | 25,280 exact | 25,280 bit exact | 12,640 / 790 bit exact |
| Philox4x32-10 | 790 / 790 exact | 25,280 exact | 25,280 bit exact | 12,640 / 790 bit exact |

Parameters cover five seeds, each bit of the 64-bit subsequence and offset,
unsigned 64-bit maxima, carry combinations, and 100 random 64-bit triples.
Uniform and normal are also interleaved to verify cached results and state advancement.

The central NPU test of the rebuilt final-source library covers eight triples per generator:
16 integer outputs, eight uniforms, and eight normals per triple. Both integer
streams, uniform bits, and final integer states match the original NVIDIA host
header. **All 128 normals pass `rtol=1e-5`, `atol=1e-6`**, with maximum absolute
errors 2.384185791e-7 (XORWOW) and 1.192092896e-7 (Philox).
Evidence: `src/build/rng_device_verification.json`, status `passed`.
The earlier volatile candidate passed the same checks; its report remains at
`src/build/rng_volatile_candidate_verification.json`. Re-run the final library with:

```bash
python3 src/tests/rng/device_verify.py --library src/build/libhelios_rng_device.so --reference src/build/libhelios_rng_reference.so --report src/build/rng_device_verification.json --device 0
```

Final library SHA256:
`e60a0761688f97a2ce3298b03647280778afad10009e18d4746684433fa82dee`.
Final header SHA256:
`67e9d7a958e07f6277cdfddbf5367e22cb6f531f004e6e190ef52407de9fc1a3`.

Compilation uses CANN 9.3.0 BiSheng:
`-x asc -cce-enable-puresimt --npu-arch=dav-3510 -O2 -std=c++17 -ffp-contract=off`.
The comparison oracle executes NVIDIA's host math, so **CUDA-device normal bit
matching remains UNDETERMINED**. Neither the host nor NPU checks establish equality
to CUDA's native `__sincosf` implementation.
