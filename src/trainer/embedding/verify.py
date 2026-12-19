#!/usr/bin/env python3
"""Verify the standalone embedding module against NumPy and NVIDIA cuRAND.

Run inside the CANN container after building trainer/embedding/module.asc:
  python3 src/trainer/embedding/verify.py --library src/build/libhelios_embedding.so
The RNG oracle is compiled directly from the original NVIDIA headers by
src/tests/rng/reference.cpp. This harness never substitutes another RNG.
"""
import argparse
import ctypes as C
import json
import traceback
from pathlib import Path
import numpy as np

P = C.c_void_p
U = C.c_uint32
Z = C.c_size_t


class Meta(C.Structure):
    _fields_ = [("fcb_index", C.c_int), ("embedding_bytes", C.c_int),
                ("chunk_row_bytes", Z), ("chunk_rows", Z),
                ("chunk_count", Z), ("chunk_store_vec", P)]


class Slice(C.Structure):
    _fields_ = [("slice_begin", Z), ("weight_begin", Z), ("opt_data_dim", Z)]


class Params(C.Structure):
    _fields_ = [("grad_smem_bytes", C.c_int), ("opt_smem_bytes", C.c_int),
                ("opt_ext_smem_bytes", C.c_int), ("total_smem_bytes", C.c_int),
                ("global_step", Z), ("update_by_mini_batch", C.c_bool),
                ("update_by_avg", C.c_bool), ("ignore_zero_grad", C.c_bool)]


class AdaCount(C.Structure):
    _fields_ = [("init_state_value", C.c_float), ("clip_state_value", C.c_float),
                ("weight_decay", C.c_float), ("ignore_zero_grad", C.c_bool),
                ("nan_log_interval", C.c_int)]


class SGD(C.Structure):
    _fields_ = [("weight_decay", C.c_float), ("nan_log_interval", C.c_int)]


class InitConfig(C.Structure):
    _fields_ = [("init_type", C.c_int), ("low", C.c_float), ("high", C.c_float)]


def runtime_type(custom):
    class Runtime(C.Structure):
        _fields_ = [("custom_config", custom), ("weight_dim", C.c_int),
                    ("slice_data_dim", C.c_int), ("opt_data_dim", C.c_int),
                    ("opt_external_buffer_dim", C.c_int),
                    ("state_offsets", C.c_int * 3), ("is_store_w", C.c_bool),
                    ("call_cuda_sync_after_opt", C.c_bool),
                    ("is_loss_aware", C.c_bool), ("lr", C.c_float),
                    ("init_factor", C.c_float), ("init_config", InitConfig)]
    return Runtime


class RngReference:
    def __init__(self, path):
        self.lib = C.CDLL(str(path))
        for kind in ("xorwow", "philox"):
            size = getattr(self.lib, f"helios_reference_{kind}_size")
            size.argtypes, size.restype = [], Z
            init = getattr(self.lib, f"helios_reference_{kind}_init")
            init.argtypes = [C.c_uint64, C.c_uint64, C.c_uint64, P]
            init.restype = None
            uniform = getattr(self.lib, f"helios_reference_{kind}_uniform")
            uniform.argtypes, uniform.restype = [P], C.c_float
            normal = getattr(self.lib, f"helios_reference_{kind}_normal")
            normal.argtypes, normal.restype = [P], C.c_float

    def state(self, kind, seed, sequence, offset=0):
        size = getattr(self.lib, f"helios_reference_{kind}_size")()
        # Overallocate and align explicitly for the 16-byte Philox ABI.
        backing = C.create_string_buffer(size + 15)
        address = (C.addressof(backing) + 15) & ~15
        C.memset(address, 0, size)
        getattr(self.lib, f"helios_reference_{kind}_init")(
            seed, sequence, offset, address)
        return backing, address, size

    def uniform(self, kind, state):
        return np.float32(getattr(self.lib, f"helios_reference_{kind}_uniform")(state[1]))

    def normal(self, kind, state):
        return np.float32(getattr(self.lib, f"helios_reference_{kind}_normal")(state[1]))

    @staticmethod
    def bytes(state):
        return np.frombuffer(C.string_at(state[1], state[2]), np.uint8).copy()


def round_bits(value, probability):
    """Independent scalar IEEE-754 oracle for the archived 10-bit mantissa."""
    value = np.float32(value)
    bits = int(np.asarray(value).view(np.uint32))
    if not np.isfinite(value):
        return bits
    number, remainder, sign = bits >> 13, bits & 8191, bits >> 31
    up = number + int(remainder != 0 and sign == 0)
    down = number + int(remainder != 0 and sign != 0)
    vf_up = np.array(np.uint32((up << 13) & 0xffffffff)).view(np.float32)
    vf_down = np.array(np.uint32((down << 13) & 0xffffffff)).view(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        chance = np.float32(np.float32(value - vf_down) / np.float32(vf_up - vf_down))
    return ((up if probability <= chance else down) << 13) & 0xffffffff


def pack_row(row, extra, threads, reference=None, seed=0, sequence=0):
    row = np.asarray(row, np.float32)
    n = len(row) - 1
    rounded = np.empty(n, np.uint32)
    for tid in range(threads):
        state = reference.state("philox", seed, sequence, tid) if reference else None
        for i in range(tid, n, threads):
            probability = reference.uniform("philox", state) if state else np.float32(.5)
            rounded[i] = round_bits(row[i], probability)
    result = np.zeros(row.nbytes, np.uint8)
    hi = result.view(np.uint16)
    hi[:n] = (rounded >> 16).astype(np.uint16)
    packed = bytearray()
    for begin in range(0, n, 8):
        group = 0
        for i in range(begin, min(begin + 8, n)):
            group |= (int(rounded[i] >> 13) & 7) << (3 * (7 - i % 8))
        packed.extend(group.to_bytes(3, "big"))
    capacity = extra * 2
    written = min(len(packed), capacity)
    result[2*n:2*n+written] = np.frombuffer(bytes(packed[:written]), np.uint8)
    hi[n + extra:n + extra + 2] = row.view(np.uint16)[2*n:2*n+2]
    return result


def unpack_row(packed, float_num, extra):
    n = float_num - 1
    hi = np.asarray(packed, np.uint8).view(np.uint16)
    needed = ((n + 7) // 8) * 3
    read = min(needed, extra * 2)
    bits = np.zeros(float_num, np.uint32)
    mantissas = bytes(packed[2*n:2*n+read]) + b"\0"
    preserved = min(n, (read // 3) * 8)
    for i in range(n):
        low = 0
        if i < preserved:
            byte = i * 3 // 8
            two = (mantissas[byte] << 8) | mantissas[byte + 1]
            low = (two >> (13 - (i * 3) % 8)) & 7
        bits[i] = (int(hi[i]) << 16) | (low << 13)
    bits[n] = int(hi[n + extra]) | (int(hi[n + extra + 1]) << 16)
    return bits.view(np.float32)


class Harness:
    def __init__(self, library, reference, device, output=None):
        import torch
        import torch_npu  # noqa: F401 - registers the NPU backend
        self.torch = torch
        torch.npu.set_device(device)
        self.stream = P(torch.npu.current_stream().npu_stream)
        self.lib = C.CDLL(str(library), mode=C.RTLD_GLOBAL)
        self.reference = reference
        self.keep = []
        self.results = []
        self.output = output
        self.current_case = "initialize"
        raw = [P, U, U, Meta, Z, P, P]
        tf32 = [P, U, U, Meta, Z, Z, Z, Z, P, P]
        self.bind("k_gather", raw)
        self.bind("k_scatter_update", raw)
        self.bind("k_gather_tf32", tf32 + [C.c_uint64])
        self.bind("k_scatter_update_tf32", tf32)
        self.bind("k_compress_init_value_tf32", [P, U, U, P, P, Z, Z, Z])
        self.bind("k_curand_init", [P, U, U, C.c_int, P])
        for suffix in ("", "_sgd"):
            self.bind("k_init_embedding" + suffix,
                      [P, U, U, P, P, Z, P, C.c_int, Slice, P, P])
            self.bind("k_read_embedding" + suffix,
                      [P, U, U, Z, P, Slice, Meta, Z, P, P, P, P, C.c_bool])
            self.bind("k_update_embedding" + suffix,
                      [P, U, U, P, Slice, Meta, Z, P, P, P, P, P, P, P,
                       Params, P, P])

    def bind(self, name, types):
        function = getattr(self.lib, "helios_" + name)
        function.argtypes, function.restype = types, None

    def call(self, name, *args):
        self.current_case = name
        print(f"[RUN] {name}", flush=True)
        self.save_report("RUNNING")
        getattr(self.lib, "helios_" + name)(self.stream, *args)
        self.torch.npu.synchronize()

    def array(self, value):
        value = np.ascontiguousarray(value)
        # Use supported signed integer storage for uint32 bit patterns.
        source = value.view(np.int32) if value.dtype == np.uint32 else value
        tensor = self.torch.from_numpy(source.copy()).to("npu")
        self.keep.append(tensor)
        return tensor

    def ptr(self, tensor):
        return P(tensor.data_ptr())

    def cpu(self, tensor):
        return tensor.cpu().numpy().copy()

    def chunk(self, rows, row_bytes, embedding_bytes):
        tensor = self.array(np.asarray(rows, np.uint8).reshape(-1))
        chunks = self.array(np.array([tensor.data_ptr() + i * 2 * row_bytes
                                     for i in range((len(rows) + 1) // 2)], np.int64))
        meta = Meta(0, embedding_bytes, row_bytes, 2, (len(rows) + 1)//2,
                    self.ptr(chunks))
        return tensor, meta

    def equal(self, label, actual, expected, *, exact=True):
        self.current_case = label
        self.save_report("RUNNING")
        if exact:
            np.testing.assert_array_equal(actual, expected, err_msg=label)
        else:
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6, err_msg=label)
        self.results.append(label)
        print(f"[PASS] {label}", flush=True)
        self.save_report("RUNNING")

    def save_report(self, status, error=None):
        report={"status":status,"api_count":9,
                "optimizer_specializations":["AdaCount","SGD"],
                "checks":len(self.results),"cases":self.results.copy(),
                "current_case":self.current_case}
        if error is not None:
            report["error"]={"type":type(error).__name__,"message":str(error),
                             "traceback":traceback.format_exc()}
        if self.output:
            self.output.parent.mkdir(parents=True,exist_ok=True)
            temporary=self.output.with_suffix(self.output.suffix+".tmp")
            temporary.write_text(json.dumps(report,indent=2)+"\n")
            temporary.replace(self.output)
        return report

    def raw_transfer(self):
        # Repeated read FIDs, filtered output sentinel, and nontrivial row stride.
        rows = np.arange(5*64, dtype=np.uint8).reshape(5, 64)
        storage, meta = self.chunk(rows, 64, 28)
        indices = np.array([3, -1, 0, 3], np.int32)
        hvi = self.array(indices)
        output = self.array(np.full((4,64), 0xa5, np.uint8))
        self.call("k_gather", 4, 32, meta, 4, self.ptr(hvi), self.ptr(output))
        expected = np.full((4,64), 0xa5, np.uint8)
        for i, row in enumerate(indices):
            if row != -1: expected[i] = rows[row]
        self.equal("k_gather/repeated+filtered+stride", self.cpu(output), expected)
        incoming = np.arange(4*64, dtype=np.uint8).reshape(4,64) ^ np.uint8(0x63)
        # Distinct output rows avoid the undefined duplicate-scatter data race.
        scatter_indices = self.array(np.array([4, -1, 1, 2], np.int32))
        inp = self.array(incoming)
        self.call("k_scatter_update", 4, 32, meta, 4,
                  self.ptr(scatter_indices), self.ptr(inp))
        for i, row in enumerate([4,-1,1,2]):
            if row != -1: rows[row] = incoming[i]
        self.equal("k_scatter_update/filtered+stride", self.cpu(storage).reshape(5,64), rows)

    def tf32_transfer(self):
        for float_num in (2, 10, 18):
            n, threads = float_num-1, 32
            extra = ((((n+7)//8)*3)+1)//2
            # The packed format must fit in the archived float_num*4 row buffer.
            if 2*(n+extra+2) > float_num*4: continue
            values = np.linspace(-2.4137, 3.1903, 5*float_num, dtype=np.float32).reshape(5,float_num)
            # Last element includes a NaN payload, -0, and a noncanonical bit pattern.
            values[:, -1] = np.array([0x80000000,0x7fc01234,0x3f81abcd,0x7f800000,0x00000001],np.uint32).view(np.float32)
            source, meta = self.chunk(values.view(np.uint8).reshape(5,-1), float_num*4, n*4)
            indices = np.array([2,-1,0,2],np.int32)
            hvi = self.array(indices)
            packed = self.array(np.full((4,float_num*4),0xa5,np.uint8))
            smem = ((n+7)//8)*8
            self.call("k_gather_tf32",4,threads,meta,float_num,extra,smem,4,
                      self.ptr(hvi),self.ptr(packed),173)
            actual = self.cpu(packed)
            used = 2*(n+extra+2)
            expected = np.full_like(actual,0xa5)
            for i,row in enumerate(indices):
                if row != -1:
                    expected[i,:used] = pack_row(values[row],extra,threads,self.reference,173,int(row))[:used]
            self.equal(f"k_gather_tf32/{float_num}/original-Philox+last-bits",actual,expected)
            destination, dstmeta = self.chunk(np.full((5,float_num*4),0x5a,np.uint8),float_num*4,n*4)
            scatter_hvi = self.array(np.array([4,-1,1,3],np.int32))
            decomp_smem = extra*2+1
            self.call("k_scatter_update_tf32",4,threads,dstmeta,float_num,extra,
                      decomp_smem,4,self.ptr(scatter_hvi),self.ptr(packed))
            out = np.full((5,float_num*4),0x5a,np.uint8)
            for i,row in enumerate([4,-1,1,3]):
                if row != -1: out[row] = unpack_row(expected[i],float_num,extra).view(np.uint8)
            self.equal(f"k_scatter_update_tf32/{float_num}/last-bits",self.cpu(destination).reshape(out.shape),out)
            inplace = self.array(values.copy())
            empty = self.array(np.array([3,1],np.int32))
            self.call("k_compress_init_value_tf32",2,threads,self.ptr(inplace),
                      self.ptr(empty),float_num,extra,smem)
            want = values.view(np.uint8).reshape(5,-1).copy()
            for row in (3,1): want[row,:used] = pack_row(values[row],extra,threads)[:used]
            self.equal(f"k_compress_init_value_tf32/{float_num}/inplace",self.cpu(inplace).view(np.uint8).reshape(want.shape),want)

    def rng_init(self, seed=719, blocks=2, threads=32):
        size = self.reference.lib.helios_reference_xorwow_size()
        states = self.array(np.full((blocks*threads,size),0x93,np.uint8))
        self.call("k_curand_init",blocks,threads,seed,self.ptr(states))
        actual = self.cpu(states)
        references = [self.reference.state("xorwow",seed,i) for i in range(blocks*threads)]
        # NVIDIA leaves alignment padding bytes unspecified; all API fields are checked.
        valid = np.r_[np.arange(36),np.arange(40,48)]
        expected = np.stack([self.reference.bytes(s) for s in references])
        self.equal("k_curand_init/original-XORWOW+state-index",actual[:,valid],expected[:,valid])
        return states, references

    def optimizer(self, kind, init_factor):
        custom = AdaCount(2.,20.,.07,False,1) if kind == "adacount" else SGD(.07,1)
        dim = 4
        typ = runtime_type(type(custom))
        cfg = typ(custom,dim,dim+(kind=="adacount"),dim+(kind=="adacount"),0,
                  (C.c_int*3)(0,0,0),True,kind=="adacount",True,.13,init_factor,InitConfig(0,0,1))
        config = self.array(np.frombuffer(bytes(cfg),np.uint8))
        # AscendOptimizer has exactly two normal typed pointers, no virtual table.
        opt = self.array(np.array([config.data_ptr(),0],np.int64))
        return opt, cfg

    def init_embedding(self, kind):
        suffix = "" if kind == "adacount" else "_sgd"
        for factor in (-.25,.75):
            opt,cfg = self.optimizer(kind,factor)
            states,reference_states = self.rng_init(917,2,32)
            rows = np.full((5,64),0x37,np.uint8)
            data = self.array(rows)
            # grid=2 loops through 3 rows; state_idx remains original block*threads+tid.
            empty_values = np.array([4,1,3],np.int32)
            empty = self.array(empty_values)
            masks = np.array([0,1,0,0,0],np.int32)
            filters = self.array(masks)
            opt_dim = cfg.opt_data_dim
            self.call("k_init_embedding"+suffix,2,32,self.ptr(opt),self.ptr(empty),3,
                      self.ptr(filters),64,Slice(0,0,opt_dim),self.ptr(data),self.ptr(states))
            expected = rows.copy()
            for bid in range(2):
                for row in empty_values[bid::2]:
                    weights = expected[row,:16].view(np.float32)
                    for tid in range(4):
                        if masks[row]: weights[tid]=0
                        elif factor<=0: weights[tid]=np.float32(-factor)
                        else:
                            uniform=self.reference.uniform("xorwow",reference_states[bid*32+tid])
                            self.reference.normal("xorwow",reference_states[bid*32+tid])
                            weights[tid]=np.float32(np.float32(factor)*np.float32(uniform-np.float32(.5)))
                    if kind=="adacount" and not masks[row]: expected[row,16:20]=np.array([cfg.custom_config.init_state_value],np.float32).view(np.uint8)
                    expected[row,opt_dim*4:opt_dim*4+12]=0
            actual_data=self.cpu(data)
            self.equal(f"k_init_embedding{suffix}/factor={factor}/filtered+state-reuse",actual_data[:,:16].copy().view(np.float32),expected[:,:16].copy().view(np.float32),exact=(factor<=0))
            self.equal(f"k_init_embedding{suffix}/factor={factor}/metadata+stride",actual_data[:,16:],expected[:,16:])
            actual_states=self.cpu(states)
            expected_states=np.stack([self.reference.bytes(s) for s in reference_states])
            valid=np.arange(32)
            self.equal(f"k_init_embedding{suffix}/factor={factor}/saved-XORWOW",actual_states[:,valid],expected_states[:,valid])

    def read_update(self, kind, mini_batch):
        suffix="" if kind=="adacount" else "_sgd"
        opt,cfg=self.optimizer(kind,-.25)
        opt_dim=cfg.opt_data_dim
        rows=np.full((5,64),0x37,np.uint8)
        for row in range(5):
            rows[row,:16]=np.array([.4+row*.1,-.5-row*.1,.7+row*.2,1.1-row*.2],np.float32).view(np.uint8)
            if kind=="adacount": rows[row,16:20]=np.array([2.],np.float32).view(np.uint8)
            rows[row,opt_dim*4:opt_dim*4+12]=np.array([0,8,row==3],np.uint32).view(np.uint8)
        storage,meta=self.chunk(rows,64,opt_dim*4)
        hv=np.array([2,-1,0,3],np.int32);hvi=self.array(hv)
        offsets_values=np.array([2,3,5,6],np.int64)
        positions_values=np.array([0,7,14,21,28,35],np.int64)
        offsets,positions=self.array(offsets_values),self.array(positions_values)
        sl=Slice(0,1,opt_dim)
        for skip in (False,True):
            output=self.array(np.full(48,-777.,np.float32));expected=np.full(48,-777.,np.float32)
            for bid,row in enumerate(hv):
                value=np.zeros(4,np.float32) if skip or row==-1 or row==3 else rows[row,:16].view(np.float32)
                begin=offsets_values[bid-1] if bid else 0
                for index in range(begin,offsets_values[bid]): expected[positions_values[index]+1:positions_values[index]+5]=value
            self.call("k_read_embedding"+suffix,4,32,0,self.ptr(opt),sl,meta,4,
                      self.ptr(hvi),self.ptr(offsets),self.ptr(positions),self.ptr(output),skip)
            self.equal(f"k_read_embedding{suffix}/skip={skip}/CSR+filtered+ban",self.cpu(output),expected)
        stats_values=np.array([1,2,1,3,1,2],np.int32)
        stats=self.array(stats_values);count=self.array(np.array([3,1,4,2],np.int32))
        update_flag=self.array(np.zeros(1,np.uint32));nan=self.array(np.zeros(1,np.float32))
        align=lambda n:(n+7)&~7
        grad_bytes=0 if mini_batch else align(16)
        opt_bytes=align(opt_dim*4)
        total=grad_bytes+opt_bytes+(16*6 if mini_batch else 0)
        expected=rows.copy()
        for step in range(3):
            timestamps=np.array([11+step,12+step,10+step,7+step],np.uint32)
            ts=self.array(timestamps)
            grads_values=np.linspace(-.8,.9,48,dtype=np.float32)*(step+1)
            # Whole zero occurrence exercises ignore_zero_grad on mini-batches.
            grads_values[1:5]=0
            grads=self.array(grads_values)
            params=Params(grad_bytes,opt_bytes,0,total,step+1,mini_batch,step==1,True)
            # Same CSR oracle as the original API; filtered rows are excluded.
            for bid,row in enumerate(hv):
                if row==-1:continue
                extra=expected[row,opt_dim*4:opt_dim*4+12].view(np.uint32)
                if not extra[2]:
                    begin=offsets_values[bid-1] if bid else 0
                    occurrence=[grads_values[p+1:p+5].copy() for p in positions_values[begin:offsets_values[bid]]]
                    counts=stats_values[begin:offsets_values[bid]]
                    if mini_batch: batches=[(g,int(c)) for g,c in zip(occurrence,counts) if np.any(g!=0)]
                    else:
                        accumulated=np.zeros(4,np.float32)
                        for g in occurrence: accumulated=np.float32(accumulated+g)
                        batches=[(accumulated,int(sum(counts)))] if np.any(accumulated!=0) else []
                    for grad,batch in batches:
                        if params.update_by_avg:grad=np.float32(grad/np.float32(batch))
                        weights=expected[row,:16].view(np.float32)
                        if kind=="adacount":
                            state=expected[row,16:20].view(np.float32)
                            new_state=np.float32(min(np.float32(state[0]+batch),cfg.custom_config.clip_state_value))
                            eta=np.float32(np.float32(cfg.lr)/np.sqrt(new_state,dtype=np.float32))
                        else:eta=np.float32(cfg.lr)
                        dx=np.float32(grad+np.float32(np.float32(cfg.custom_config.weight_decay)*weights))
                        weights[:]=np.float32(weights-np.float32(eta*dx))
                        if kind=="adacount":state[0]=new_state
                extra[1]=max(int(extra[1]),int(timestamps[bid]))
                if extra[0]==0:extra[0]=timestamps[bid]
            self.call("k_update_embedding"+suffix,4,4,self.ptr(opt),sl,meta,4,
                      self.ptr(hvi),self.ptr(offsets),self.ptr(positions),self.ptr(ts),
                      self.ptr(stats),self.ptr(count),self.ptr(grads),params,
                      self.ptr(nan),self.ptr(update_flag))
            actual=self.cpu(storage).reshape(5,64)
            # Check padding/metadata exactly and floating weights/states with FP32 tolerance.
            self.equal(f"k_update_embedding{suffix}/mini={mini_batch}/step={step}/weights",actual[:,:opt_dim*4].copy().view(np.float32),expected[:,:opt_dim*4].copy().view(np.float32),exact=False)
            self.equal(f"k_update_embedding{suffix}/mini={mini_batch}/step={step}/ts+stride",actual[:,opt_dim*4:],expected[:,opt_dim*4:])
            self.equal("k_update_embedding/finite-flag",self.cpu(update_flag),np.zeros(1,np.int32))
        before=self.cpu(storage)
        nan.fill_(1)
        self.call("k_update_embedding"+suffix,4,4,self.ptr(opt),sl,meta,4,
                  self.ptr(hvi),self.ptr(offsets),self.ptr(positions),self.ptr(ts),
                  self.ptr(stats),self.ptr(count),self.ptr(grads),params,
                  self.ptr(nan),self.ptr(update_flag))
        self.equal("k_update_embedding/has_nan_inf_skip",self.cpu(storage),before)

    def helpers(self):
        function=self.lib.helios_embedding_verify_helpers
        function.argtypes,function.restype=[P,P],None
        result=self.array(np.zeros((64,8),np.uint32))
        function(self.stream,self.ptr(result))
        self.torch.npu.synchronize()
        expected=np.zeros((64,8),np.uint32)
        for gid in range(64):
            lane=gid%32
            base=(lane//8)*8
            active=[i for i in range(base,base+8) if i%3==0]
            expected[gid]=[lane,gid//8,len(active),active[0]-base,base,active[0],1,0]
        self.equal("Tile<8>/lane+subgroup+ballot+shuffle",self.cpu(result).view(np.uint32),expected)

    def run(self):
        self.helpers()
        self.raw_transfer()
        self.tf32_transfer()
        self.rng_init()
        for kind in ("adacount","sgd"):
            self.init_embedding(kind)
            for mini in (False,True):self.read_update(kind,mini)
        return self.save_report("PASS")


def main():
    root=Path(__file__).resolve().parents[3]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library",type=Path,default=root/"src/build/libhelios_embedding.so")
    parser.add_argument("--rng-reference",type=Path,default=Path("/tmp/helios_ascendc_work/libhelios_rng_reference.so"))
    parser.add_argument("--device",type=int,default=0)
    parser.add_argument("--output",type=Path,default=root/"src/build/embedding/verification.json")
    args=parser.parse_args()
    if not args.library.is_file() or not args.rng_reference.is_file():
        parser.error("Build the embedding module and original NVIDIA RNG oracle first.")
    harness=None
    try:
        harness=Harness(args.library.resolve(),RngReference(args.rng_reference.resolve()),args.device,args.output)
        report=harness.run()
    except BaseException as error:
        if harness is not None:
            report=harness.save_report("FAIL",error)
        else:
            report={"status":"FAIL","checks":0,"cases":[],"current_case":"initialize",
                    "error":{"type":type(error).__name__,"message":str(error),
                             "traceback":traceback.format_exc()}}
            if args.output:
                args.output.parent.mkdir(parents=True,exist_ok=True)
                args.output.write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(report,indent=2),flush=True)
        raise
    text=json.dumps(report,indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(text+"\n")


if __name__=="__main__":main()
