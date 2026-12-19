#!/usr/bin/env python3
"""Compare our API with the unmodified NVIDIA header's host implementation."""
import argparse
import ctypes as ct
import json
import random
import struct


def state(size):
    storage = ct.create_string_buffer(size + 15)
    pointer = ct.c_void_p((ct.addressof(storage) + 15) & ~15)
    return storage, pointer


def bind(library, prefix, kind):
    functions = {}
    for operation, result, args in [
        ('size', ct.c_size_t, []),
        ('init', None, [ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_void_p]),
        ('next', ct.c_uint32, [ct.c_void_p]),
        ('uniform', ct.c_float, [ct.c_void_p]),
        ('normal', ct.c_float, [ct.c_void_p]),
    ]:
        f = getattr(library, f'helios_{prefix}_{kind}_{operation}')
        f.restype, f.argtypes = result, args
        functions[operation] = f
    return functions


def bits(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', required=True)
    parser.add_argument('--compatibility', required=True)
    parser.add_argument('--output')
    args = parser.parse_args()
    reference, compatibility = ct.CDLL(args.reference), ct.CDLL(args.compatibility)
    max64 = (1 << 64) - 1
    seeds = [0, 1, 42, 0xDEADBEEF01234567, max64]
    # Every bit of subsequence and offset is exercised separately, followed by
    # carry-heavy combinations and random 64-bit values.
    cases = [(seed, 0, 0) for seed in seeds]
    for seed in seeds:
        cases += [(seed, 1 << bit, 0) for bit in range(64)]
        cases += [(seed, 0, 1 << bit) for bit in range(64)]
        cases += [(seed, seq, offset) for seq, offset in [
            (1, 3), (31, 127), (255, 256), (65535, 17),
            (max64, 0), (0, max64), (max64, max64),
            (max64 - 1, max64 - 3), (0xAAAAAAAAAAAAAAAA, 0x5555555555555555),
        ]]
    randomizer = random.Random(947130)
    cases += [(randomizer.getrandbits(64), randomizer.getrandbits(64),
               randomizer.getrandbits(64)) for _ in range(100)]
    report = {'reference': 'unmodified NVIDIA cuRAND host inline implementation',
              'device_normal_bit_matching': 'UNVERIFIED', 'generators': {}}
    for kind, expected_size in [('xorwow', 48), ('philox', 64)]:
        original = bind(reference, 'reference', kind)
        ported = bind(compatibility, 'compat', kind)
        assert original['size']() == ported['size']() == expected_size
        refs, ref = state(expected_size)
        ours, our = state(expected_size)
        integer_draws = uniform_draws = normal_draws = normal_exact = 0
        normal_max_abs = normal_max_rel = normal_max_ulp = 0
        final_cache_exact = 0
        for seed, sequence, offset in cases:
            ct.memset(ref, 0, expected_size)
            ct.memset(our, 0, expected_size)
            original['init'](seed, sequence, offset, ref)
            ported['init'](seed, sequence, offset, our)
            assert ct.string_at(ref, expected_size) == ct.string_at(our, expected_size), (
                kind, 'initial state', seed, sequence, offset)
            for _ in range(32):
                assert original['next'](ref) == ported['next'](our), (
                    kind, 'integer', seed, sequence, offset)
                integer_draws += 1
            for _ in range(16):
                assert bits(original['uniform'](ref)) == bits(ported['uniform'](our)), (
                    kind, 'uniform', seed, sequence, offset)
                uniform_draws += 1
            # Interleave uniform/normal exactly as EmbeddingOptimizer does.
            # This also checks the Box-Muller cache does not consume integers.
            for _ in range(16):
                assert bits(original['uniform'](ref)) == bits(ported['uniform'](our))
                expected_normal = original['normal'](ref)
                actual_normal = ported['normal'](our)
                error = abs(actual_normal - expected_normal)
                assert error <= 1e-6 + 1e-5 * abs(expected_normal), (
                    kind, 'host normal', seed, sequence, offset,
                    actual_normal, expected_normal)
                expected_bits, actual_bits = bits(expected_normal), bits(actual_normal)
                assert expected_bits == actual_bits, (kind, 'host normal bits',
                    seed, sequence, offset, actual_normal, expected_normal)
                normal_exact += expected_bits == actual_bits
                normal_max_abs = max(normal_max_abs, error)
                normal_max_rel = max(normal_max_rel,
                    error / max(abs(expected_normal), 1e-30))
                normal_max_ulp = max(normal_max_ulp, abs(expected_bits - actual_bits))
                uniform_draws += 1
                normal_draws += 1
            original_state = ct.string_at(ref, expected_size)
            ported_state = ct.string_at(our, expected_size)
            cache_offset = 32 if kind == 'xorwow' else 52
            assert original_state[:cache_offset] == ported_state[:cache_offset]
            assert original_state[cache_offset + 4:] == ported_state[cache_offset + 4:]
            expected_cache = struct.unpack_from('<f', original_state, cache_offset)[0]
            actual_cache = struct.unpack_from('<f', ported_state, cache_offset)[0]
            assert abs(actual_cache - expected_cache) <= 1e-6 + 1e-5 * abs(expected_cache)
            assert bits(actual_cache) == bits(expected_cache), (kind, 'final cache bits')
            final_cache_exact += bits(actual_cache) == bits(expected_cache)
        report['generators'][kind] = {'state_size': expected_size,
            'initial_states_bit_matching': len(cases),
            'integer_draws_bit_matching': integer_draws,
            'uniform_draws_bit_matching': uniform_draws,
            'host_normal_draws_checked': normal_draws,
            'host_normal_draws_bit_matching': normal_exact,
            'host_normal_max_abs_error': normal_max_abs,
            'host_normal_max_rel_error': normal_max_rel,
            'host_normal_max_ulp_error': normal_max_ulp,
            'host_normal_atol': 1e-6, 'host_normal_rtol': 1e-5,
            'final_integer_states_bit_matching': len(cases),
            'final_float_caches_bit_matching': final_cache_exact}
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        from pathlib import Path
        Path(args.output).write_text(text + '\n')


if __name__ == '__main__':
    main()
