"""Compare archived CUDA kernel declarations with Ascend C declarations."""
import hashlib
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]

DEVICE_HEADER_STEMS = {"chunk_store_gpu", "embedding_amp_gpu", "embedding_kernel_utils"}
RENAMED_PARAMETERS = {
    "ChunkStoreGPUMeta": "ChunkStoreNPUMeta",
    "d_input_rank_offsets_gpu": "d_input_rank_offsets_npu",
    "d_input_var_offsets_in_rank_gpu": "d_input_var_offsets_in_rank_npu",
    "d_var_sizes_gpu": "d_var_sizes_npu",
}


def clean(s):
    s=re.sub(r'/\*.*?\*/','',s,flags=re.S)
    return re.sub(r'//[^\n]*','',s)


def kernels(s):
    s=clean(s)
    s=re.sub(r'__launch_bounds__\s*\([^)]*\)','',s)
    s=re.sub(r'__attribute__\s*\(\(launch_bounds\([^)]*\)\)\)','',s)
    found={}
    for m in re.finditer(r'__global__\s+(?:__aicore__\s+)?(?:inline\s+)?void\s+(\w+)\s*\(',s):
        begin=m.end();pos=begin;depth=1
        while pos<len(s) and depth:
            depth+=(s[pos]=='(')-(s[pos]==')');pos+=1
        if depth:continue
        tail=s[pos:].lstrip()
        if not tail.startswith('{'):continue
        args=s[begin:pos-1]
        args=re.sub(r'\s+',' ',args).strip()
        args=re.sub(r'\s*([*,&])\s*',r'\1',args)
        found.setdefault(m.group(1),[]).append(args)
    return found


def ascend_path(cuda_path):
    path = Path(*(part.replace("gpu", "npu") for part in cuda_path.parts))
    if cuda_path.suffix == ".cu":
        return path.with_suffix(".asc")
    if cuda_path.suffix == ".cuh":
        extension = "_device.h" if cuda_path.stem in DEVICE_HEADER_STEMS else ".h"
        return path.with_name(path.stem + extension)
    if cuda_path.as_posix() == "trainer/optimizer/cuda/impl/adacount/adacount.h":
        return path.with_name("adacount_impl.h")
    return path


def ascend_parameters(signature):
    return re.sub(r"\b\w+\b", lambda token: RENAMED_PARAMETERS.get(token[0], token[0]), signature)


def main():
    records=[];missing=[]
    for old in sorted((ROOT/'golden').rglob('*')):
        if old.suffix not in ('.cu','.cuh','.h'):continue
        relative=old.relative_to(ROOT/'golden')
        ported_relative = ascend_path(relative)
        new = ROOT / 'src' / ported_relative
        if not new.exists():
            missing.append(str(relative))
            continue
        original = kernels(old.read_text())
        ported = kernels(new.read_text())
        for name, signatures in original.items():
            ported_name = name.replace("gpu_", "npu_")
            actual = ported.get(ported_name, [])
            expected = [ascend_parameters(signature) for signature in signatures]
            records.append({
                'source': str(relative),
                'kernel': name,
                'ascend_source': str(ported_relative),
                'ascend_kernel': ported_name,
                'original_parameters': signatures,
                'ascend_parameters': actual,
                'status': 'MATCH' if all(signature in actual for signature in expected) else 'DIFFERENT',
            })
    output={'status':'passed' if not missing and all(x['status']=='MATCH' for x in records) else 'failed','kernel_definition_records':len(records),'unique_kernel_names':len(set(x['kernel'] for x in records)),'missing_source_files':missing,'records':records,'scope':'Original __global__ typed argument lists after documented NPU renames; does not assert external framework ABI or numerical equality.'}
    p=ROOT/'src/build/interface_verification.json';p.parent.mkdir(exist_ok=True);p.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:v for k,v in output.items() if k!='records'}))
    for r in records:
        if r['status']!='MATCH':print(json.dumps(r))
    raise SystemExit(output['status']!='passed')

if __name__=='__main__':main()
