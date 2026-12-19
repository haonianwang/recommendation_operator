#!/usr/bin/env python3
"""Build the original licensed CUDA-header oracle and portable compatibility."""
import argparse
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('--cuda-include', required=True,
                    help='Original NVIDIA include directory containing curand_kernel.h')
parser.add_argument('--output-dir', default='/tmp/helios_ascendc_work')
args = parser.parse_args()
here = Path(__file__).resolve().parent
output = Path(args.output_dir).resolve()
output.mkdir(parents=True, exist_ok=True)
common = ['g++', '-std=c++17', '-O2', '-ffp-contract=off', '-shared', '-fPIC']
for source, includes, target in [
    ('reference.cpp', [args.cuda_include], 'libhelios_rng_reference.so'),
    ('compatibility.cpp', [str(here.parents[1] / 'include')],
     'libhelios_rng_compatibility.so'),
]:
    command = common + ['-I' + include for include in includes] + [
        str(here / source), '-o', str(output / target)]
    subprocess.run(command, check=True)
    print(output / target)
