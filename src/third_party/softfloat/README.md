# Berkeley SoftFloat 3e subset

Source: https://www.jhauser.us/arithmetic/SoftFloat-3e.zip
Official release archive SHA256: `21130ce885d35c1fe73fc1e1bf2244178167e05c6747cad5f450cc991714c746`.
License: BSD 3-Clause, reproduced in LICENSE.txt and all adapted source notices.

`softfloat_inline.h` contains only the FP64 add, subtract, multiply, divide,
square root, integer-to-FP64 and FP32/FP64 conversions and their dependencies.
Algorithms and reciprocal/square-root seed constants are unchanged from Release
3e, using the 8086-SSE NaN policy. Every adapted body is labeled with its
upstream source path.

Device adaptations: all functions are inline and use the caller-supplied
`HELIOS_FP64_HD` qualifier; 32-bit integer CLZ builtins replace the original CLZ
table (FP64 normalization checks the high and low 32-bit words separately,
because the CANN 9.3 pure SIMT scheduler crashes on the native 64-bit CLZ opcode);
the four 16-element seed tables become pure switch functions; round-nearest,
ties-to-even and tininess-after-rounding are constant; floating exception
flag writes are ignored. There are no mutable global variables, native double
operations, dynamic allocations, function pointers or 128-bit integer types.
The 128-bit multiplication uses the original pair of 64-bit words.

FP64 `pow` is not provided. SoftFloat contains no transcendental functions.
This subset deliberately has no approximate FP32 fallback for FP64 arithmetic.

Adapted upstream files:

- `source/s_approxRecip_1Ks.c`
- `source/s_approxRecipSqrt_1Ks.c`
- `source/s_shiftRightJam32.c`
- `source/s_shiftRightJam64.c`
- `source/s_shortShiftRightJam64.c`
- `source/s_mul64To128.c`
- `source/s_normSubnormalF32Sig.c`
- `source/s_normSubnormalF64Sig.c`
- `source/s_roundPackToF32.c`
- `source/s_roundPackToF64.c`
- `source/s_normRoundPackToF64.c`
- `source/s_approxRecip32_1.c`
- `source/s_approxRecipSqrt32_1.c`
- `source/8086-SSE/s_f32UIToCommonNaN.c`
- `source/8086-SSE/s_f64UIToCommonNaN.c`
- `source/8086-SSE/s_commonNaNToF32UI.c`
- `source/8086-SSE/s_commonNaNToF64UI.c`
- `source/8086-SSE/s_propagateNaNF64UI.c`
- `source/s_addMagsF64.c`
- `source/s_subMagsF64.c`
- `source/f64_add.c`
- `source/f64_sub.c`
- `source/f64_mul.c`
- `source/f64_div.c`
- `source/f64_sqrt.c`
- `source/f32_to_f64.c`
- `source/f64_to_f32.c`
- `source/i64_to_f64.c`
- `source/ui64_to_f64.c`
