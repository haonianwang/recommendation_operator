"""NPU RNG comparison to the original NVIDIA header executed on CPU."""
import argparse,ctypes as C,json
from pathlib import Path
import numpy as np
import torch
import torch_npu
ap=argparse.ArgumentParser();ap.add_argument('--library',required=True);ap.add_argument('--reference',required=True);ap.add_argument('--report',required=True);ap.add_argument('--device',type=int,default=0)
a=ap.parse_args();torch.npu.set_device(a.device);s=torch.npu.current_stream();lib=C.CDLL(a.library);ref=C.CDLL(a.reference)
m=(1<<64)-1
cases=[(0,0,0),(1,0,1),(0xdeadbeef01234567,17,31),(m,0,0),(1,1<<63,1),(m,m,m),(0x12345678abcdef98,31,1<<63),(7,129,257)]
report={'reference':'original NVIDIA cuRAND host header; CUDA-device normal comparison not performed','generators':{}}
for kind,size in [('xorwow',48),('philox',64)]:
 fn=getattr(lib,'helios_rng_'+kind+'_device');fn.argtypes=[C.c_void_p]*8+[C.c_uint32]
 init=getattr(ref,'helios_reference_'+kind+'_init');init.argtypes=[C.c_uint64]*3+[C.c_void_p]
 methods=[]
 for suffix,type_ in [('next',C.c_uint32),('uniform',C.c_float),('normal',C.c_float)]:
  f=getattr(ref,'helios_reference_'+kind+'_'+suffix);f.argtypes=[C.c_void_p];f.restype=type_;methods.append(f)
 seed=[torch.from_numpy(np.array([c[i] for c in cases],np.uint64).view(np.int64)).npu() for i in range(3)]
 ints=torch.zeros((len(cases),16),dtype=torch.int32,device=f'npu:{a.device}');uni=torch.zeros((len(cases),8),device=f'npu:{a.device}');nor=torch.zeros_like(uni);state=torch.zeros((len(cases),size),dtype=torch.uint8,device=f'npu:{a.device}')
 s.synchronize();fn(s.npu_stream,*[x.data_ptr() for x in seed],ints.data_ptr(),uni.data_ptr(),nor.data_ptr(),state.data_ptr(),len(cases));s.synchronize()
 eu=[];ef=[];en=[];es=[]
 for seed_,seq,off in cases:
  raw=C.create_string_buffer(size+16);ptr=C.c_void_p((C.addressof(raw)+15)&~15)
  init(seed_,seq,off,ptr);eu.append([methods[0](ptr) for _ in range(16)]);ef.append([methods[1](ptr) for _ in range(8)]);en.append([methods[2](ptr) for _ in range(8)]);es.append(np.frombuffer(C.string_at(ptr,size),np.uint8).copy())
 actuali=ints.cpu().numpy().view(np.uint32);expectedi=np.array(eu,np.uint32);np.testing.assert_array_equal(actuali,expectedi)
 actualu=uni.cpu().numpy();expectedu=np.array(ef,np.float32);np.testing.assert_array_equal(actualu.view(np.uint32),expectedu.view(np.uint32))
 actualn=nor.cpu().numpy();expectedn=np.array(en,np.float32);np.testing.assert_allclose(actualn,expectedn,rtol=1e-5,atol=1e-6)
 actuals=state.cpu().numpy();expecteds=np.array(es,np.uint8)
 # Cached normal floating values depend on device libm; integer/counter/flags
 # fields remain exact. Padding and unused double-normal caches are excluded.
 mask=np.ones(size,bool);mask[32:] = False if kind=='xorwow' else True
 if kind=='philox':mask[52:]=False
 np.testing.assert_array_equal(actuals[:,mask],expecteds[:,mask])
 report['generators'][kind]={'cases':len(cases),'integers_exact':True,'uniform_bits_exact':True,'integer_state_exact':True,'normal_host_max_abs_error':float(np.max(np.abs(actualn-expectedn))),'normal_cuda_device':'UNDETERMINED'}
 print(kind,report['generators'][kind],flush=True)
report['status']='passed';Path(a.report).write_text(json.dumps(report,indent=2)+'\n')
