"""Independent small-case checks for the original comm kernel interfaces."""
import argparse
import ctypes as C
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch_npu  # noqa: F401


class Runner:
    def __init__(self, library, device):
        torch.npu.set_device(device)
        self.device = f'npu:{device}'
        self.stream = torch.npu.current_stream(device)
        self.lib = C.CDLL(str(Path(library).resolve()))
        self.results = []
        self.keep = []
        self.declarations = {}
        header = Path(__file__).parents[1] / 'trainer/ops/comm/comm_launch.h'
        for name, args in re.findall(r'extern "C" void (\w+)\(([^;]+)\);', header.read_text()):
            self.declarations[name] = [self.ctype(a.strip()) for a in args.split(',')]

    @staticmethod
    def ctype(arg):
        if '*' in arg:
            return C.c_void_p
        if 'uint16_t' in arg or '__half ' in arg:
            return C.c_uint16
        if 'float ' in arg:
            return C.c_float
        if 'double ' in arg:
            return C.c_double
        if 'int64_t' in arg or 'long long' in arg:
            return C.c_int64
        if 'unsigned' in arg or 'uint32_t' in arg:
            return C.c_uint32
        return C.c_int32

    def tensor(self, data, dtype=None):
        if dtype == torch.bfloat16:
            t = torch.as_tensor(data, dtype=torch.float32).to(dtype).to(self.device)
        else:
            a = np.asarray(data)
            if a.dtype == np.float64:
                a = a.view(np.int64)
            t = torch.from_numpy(a.copy()).to(self.device)
            if dtype is not None:
                t = t.to(dtype)
        self.keep.append(t)
        return t

    def ptrs(self, tensors):
        return self.tensor(np.asarray([t.data_ptr() for t in tensors], np.int64))

    def actual(self, tensor, fp64=False):
        a = tensor.cpu().numpy() if tensor.dtype != torch.bfloat16 else tensor.float().cpu().numpy()
        return a.view(np.float64) if fp64 else a

    def call(self, name, *args, grid=2, block=512):
        fn = getattr(self.lib, name)
        fn.argtypes = self.declarations[name]
        fn.restype = None
        values = [a.data_ptr() if isinstance(a, torch.Tensor) else a for a in args]
        self.stream.synchronize()
        fn(*values, grid, block, self.stream.npu_stream)
        self.stream.synchronize()

    def check(self, actual, expected, dtype=None):
        tol = 0 if np.issubdtype(np.asarray(expected).dtype, np.integer) else 1e-6
        if dtype == torch.float16:
            tol = 1e-3
        if dtype == torch.bfloat16:
            tol = 8e-3
        np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol, equal_nan=True)

    def case(self, name, fn):
        self.keep = []
        try:
            fn()
            self.results.append({'name': name, 'status': 'passed'})
            print('PASS', name, flush=True)
        except Exception as exc:
            self.results.append({'name': name, 'status': 'failed', 'error': str(exc)})
            print('FAIL', name, str(exc)[:400], flush=True)

    def run(self):
        for tag, npdt in [('f32', np.float32), ('i32', np.int32), ('f64', np.float64)]:
            if not hasattr(self.lib, 'helios_init_' + tag):
                continue
            for n in (0, 7, 1025):
                def test(tag=tag, npdt=npdt, n=n):
                    buf = self.tensor(np.full(n + 2, -19, npdt))
                    view = buf[1:n+1]
                    self.call('helios_init_' + tag, 1.5 if tag != 'i32' else 3, view, n)
                    a = self.actual(buf, tag == 'f64')
                    expected = np.full(n+2, -19, npdt)
                    expected[1:n+1] = 1.5 if tag != 'i32' else 3
                    self.check(a, expected)
                self.case(f'init_{tag}_{n}_guards', test)
        self.case('init_bf16_bits', self.init_bf16)
        self.case('init_f16_bits', self.init_f16)
        for tag, dtype in [('f32', torch.float32), ('f16', torch.float16), ('bf16', torch.bfloat16)]:
            for dim in (7, 63, 257, 1025):
                for direction in ('forward', 'backward'):
                    self.case(f'pool_{direction}_{tag}_{dim}',
                              lambda tag=tag,dtype=dtype,dim=dim,direction=direction: self.pool(tag,dtype,dim,direction))
            self.case('transpose_' + tag, lambda tag=tag,dtype=dtype: self.transpose(tag,dtype))
        for tag, dtype in [('f32', torch.float32), ('f16', torch.float16), ('bf16', torch.bfloat16), ('i32', torch.int32), ('i64', torch.int64)]:
            self.case('transpose_v2_' + tag, lambda tag=tag,dtype=dtype: self.transpose_v2(tag,dtype))
        self.case('assign_edges_duplicates', self.assign)
        self.case('size_tensor_duplicates', self.size)
        self.case('unpack_allgather_ranks', self.unpack)
        self.case('unpack_segments', lambda: self.segments(False))
        self.case('unpack_segments_add', lambda: self.segments(True))
        self.case('element_wise_mul_pointer_lists', self.scale)
        for tag, npdt in [('f32', np.float32), ('f64', np.float64)]:
            for idx in ('i32','i64'):
                for tile in (8,16):
                    name=f'helios_unsorted_segment_{tag}_{idx}_t{tile}'
                    if hasattr(self.lib,name):
                        self.case(name, lambda name=name,npdt=npdt,idx=idx,tile=tile: self.segment(name,npdt,idx,tile))

    def init_bf16(self):
        t=self.tensor(np.zeros(13,np.float32),torch.bfloat16)
        self.call('helios_init_bf16',0x3fc0,t,13)
        self.check(self.actual(t),np.full(13,1.5,np.float32),torch.bfloat16)

    def init_f16(self):
        t=self.tensor(np.zeros(13,np.float16),torch.float16)
        bits=int(np.asarray(1.5,np.float16).view(np.uint16))
        self.call('helios_init_f16_bits',bits,t,13)
        np.testing.assert_array_equal(self.actual(t).view(np.uint16),np.full(13,1.5,np.float16).view(np.uint16))

    def pool(self,tag,dtype,dim,direction):
        src_rows=5 if direction=='forward' else 3
        dst_rows=3 if direction=='forward' else 5
        raw=((np.arange(src_rows*dim).reshape(src_rows,dim)%13)-6).astype(np.float32)*0.125
        src=self.tensor(raw,dtype)
        ei=self.tensor(np.array([0,2,2,1,4,0],np.int32))
        eo=self.tensor(np.array([0,1,1,2,0,1],np.int32))
        out=self.tensor(np.full((dst_rows,dim),0.5,np.float32),dtype)
        expected=np.full((dst_rows,dim),0.5,np.float32)
        for i,o in zip(ei.cpu().numpy(),eo.cpu().numpy()):
            expected[o if direction=='forward' else i]+=raw[i if direction=='forward' else o]
        self.call(f'helios_npu_pooling_{direction}_{tag}',src,ei,eo,out,dim,6)
        self.check(self.actual(out),expected,dtype)

    def transpose(self,tag,dtype):
        x=self.tensor(np.arange(17,dtype=np.float32),dtype)
        starts=self.tensor(np.array([0,3,10],np.int32))
        ends=self.tensor(np.array([14,7,0],np.int32))
        y=self.tensor(np.full(17,-1,np.float32),dtype)
        self.call('helios_npu_transpose_'+tag,x,starts,ends,17,3, y,grid=1,block=32)
        expected=np.r_[np.arange(10,17),np.arange(3,10),np.arange(0,3)].astype(np.float32)
        self.check(self.actual(y),expected,dtype)

    def transpose_v2(self,tag,dtype):
        x=self.tensor(np.arange(17,dtype=np.int64 if tag=='i64' else np.int32 if tag=='i32' else np.float32),dtype)
        starts=self.tensor(np.array([0,3,10],np.int64))
        ends=self.tensor(np.array([14,7,0],np.int64))
        lengths=self.tensor(np.array([3,7,7],np.int64))
        y=torch.empty_like(x)
        self.call('helios_npu_transpose_v2_'+tag,x,starts,ends,lengths,y,grid=3,block=32)
        self.check(self.actual(y),np.r_[np.arange(10,17),np.arange(3,10),np.arange(0,3)],dtype)

    def assign(self):
        ei=self.tensor(np.array([0,2,2,1,4,0],np.int32))
        eo=self.tensor(np.array([3,1,1,2,0,3],np.int32))
        a=self.tensor(np.full(5,np.iinfo(np.int32).max,np.int32))
        b=self.tensor(np.full(5,-1,np.int32));c=self.tensor(np.zeros(1,np.int32))
        self.call('helios_generate_assign_edges',a,b,ei,eo,4,c,6,grid=1,block=32)
        self.check(self.actual(a),np.array([0,1,2,np.iinfo(np.int32).max,4],np.int32))
        self.check(self.actual(b),np.array([3,2,1,-1,0],np.int32));self.check(self.actual(c),[4])

    def size(self):
        e=self.tensor(np.array([0,2,2,1,4,0],np.int32));y=self.tensor(np.zeros(5,np.int32))
        self.call('helios_size_tensor',e,y,6)
        self.check(self.actual(y),[2,1,2,0,1])

    def unpack(self):
        x=self.tensor(np.arange(10,dtype=np.float32));outs=[self.tensor(np.full(4,-1,np.float32)),self.tensor(np.full(6,-1,np.float32))]
        self.call('helios_unpack_allgather',x,self.ptrs(outs),self.tensor(np.array([2,3],np.int32)),self.tensor(np.array([0,5],np.int64)),self.tensor(np.array([0,2],np.int32)),2,2,grid=4,block=32)
        self.check(self.actual(outs[0]),[0,1,5,6]);self.check(self.actual(outs[1]),[2,3,4,7,8,9])

    def segments(self,add):
        x=self.tensor(np.arange(11,dtype=np.float32));outs=[self.tensor(np.full(7,2,np.float32)),self.tensor(np.full(5,2,np.float32))]
        desc=self.tensor(np.array([[1,3,0,1],[6,4,1,0]],np.int64))
        self.call('helios_unpack_allgather_'+('add_with_segments' if add else 'with_segments'),x,self.ptrs(outs),desc,2,grid=2,block=32)
        a=np.full(7,2,np.float32);b=np.full(5,2,np.float32)
        a[1:4]=np.arange(1,4)+(2 if add else 0);b[:4]=np.arange(6,10)+(2 if add else 0)
        self.check(self.actual(outs[0]),a);self.check(self.actual(outs[1]),b)

    def scale(self):
        xs=[self.tensor(np.arange(n,dtype=np.float32)) for n in (0,7,1025)]
        ys=[torch.empty_like(x) for x in xs]
        self.call('helios_element_wise_mul',self.ptrs(xs),self.tensor(np.array([0,7,1025],np.int32)),self.ptrs(ys),3,0.25)
        for x,y in zip(xs,ys):self.check(self.actual(y),self.actual(x)*0.25)

    def segment(self,name,npdt,idx,tile):
        raw=np.arange(19*7,dtype=npdt).reshape(19,7)*0.125
        ids=np.array([0,0,1,2,-1,4,1,0,3,2,2,1,0,4,3,1,0,2,3],np.int32 if idx=='i32' else np.int64)
        x=self.tensor(raw);y=self.tensor(np.full((4,7),0.5,npdt));seg=self.tensor(ids)
        self.call(name,19,7,4,seg,x,y,7*((19+tile-1)//tile))
        expected=np.full((4,7),0.5,npdt)
        for i,s in enumerate(ids):
            if 0<=s<4:expected[s]+=raw[i]
        self.check(self.actual(y,npdt==np.float64),expected)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--library',required=True);ap.add_argument('--device',type=int,default=0);ap.add_argument('--report',required=True)
    args=ap.parse_args();r=Runner(args.library,args.device);r.run()
    result={'timestamp':datetime.now(timezone.utc).isoformat(),'reference':'independent NumPy mathematical oracle; CUDA execution not performed','device':r.device,'passed':sum(x['status']=='passed' for x in r.results),'failed':sum(x['status']=='failed' for x in r.results),'cases':r.results}
    Path(args.report).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'}))
    raise SystemExit(bool(result['failed']))

if __name__=='__main__':main()
