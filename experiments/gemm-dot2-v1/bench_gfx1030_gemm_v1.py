"""Compare FP16 RDNA2 dot2 GEMM to the existing rocBLAS K-major path.
Run in the portable root with ComfyUI stopped. No files are changed.
CPU/GPU numeric validation before timing. All times are isolated, not e2e.
"""
import argparse
import ctypes
import math
import os
from pathlib import Path
import statistics
import torch
import torch.nn.functional as F

ROOT=Path.cwd()
TILES=["64x64x64","128x64x32","64x128x32","128x128x32","128x128x64"]
KEEP=[]
SURVIVORS=set(range(len(TILES)))

def setup():
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("ROCm GPU required")
    torch.cuda.set_device(0)
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]!="gfx1030":
        raise RuntimeError("gfx1030 required")
    for path in ("python_embeded/Lib/site-packages/_rocm_sdk_core/bin",
                 "python_embeded/Lib/site-packages/_rocm_sdk_libraries/bin",
                 "python_embeded/Lib/site-packages/torch/lib"):
        p=ROOT/path
        if p.is_dir():
            KEEP.append(os.add_dll_directory(str(p.resolve())))
    p=Path(__file__).resolve().with_name("gfx1030_gemm_v1.dll")
    lib=ctypes.CDLL(str(p))
    KEEP.append(lib)
    fn=lib.gfx1030_gemm_fp16_v1
    fn.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*5+[ctypes.c_void_p]
    fn.restype=ctypes.c_int
    tunable=getattr(torch.cuda,"tunable",None)
    if tunable is not None:
        tunable.tuning_enable(False)
        tunable.enable(False)
    print("Torch:",torch.__version__,"HIP:",torch.version.hip,"GPU:",torch.cuda.get_device_name(0))
    print("Free VRAM:",round(torch.cuda.mem_get_info()[0]/2**20),"MiB")
    if torch.cuda.mem_get_info()[0]<2*2**30:
        raise RuntimeError("Close ComfyUI; need 2 GiB free for this isolated test")
    return fn

def call(fn,x,w,variant,gelu):
    m,k=x.shape
    n=w.shape[0]
    assert w.shape==(n,k) and w.stride()==(1,n) and x.is_contiguous()
    assert all(t.dtype==torch.float16 and t.is_cuda and t.data_ptr()%16==0 for t in (x,w))
    assert m>0 and n%8==0 and k%64==0 and x.device==w.device
    y=torch.empty((m,n),device=x.device,dtype=x.dtype)
    status=fn(x.data_ptr(),w.data_ptr(),y.data_ptr(),m,n,k,variant,int(gelu),
              torch.cuda.current_stream(x.device).cuda_stream)
    if status:
        raise RuntimeError(f"Kernel status {status} ({TILES[variant]})")
    return y

def compare(got,ref,rows,oracle,label):
    if not bool(torch.isfinite(got).all()):
        raise AssertionError(f"{label}: non-finite")
    err=(got.float()-ref.float()).abs()
    print(f"  {label:18s} max={err.max().item():.6g} mean={err.mean().item():.6g}",flush=True)
    torch.testing.assert_close(got,ref,rtol=.008,atol=.005)
    torch.testing.assert_close(got.index_select(0,rows).float(),oracle,rtol=.008,atol=.005)

@torch.inference_mode()
def case(fn,m,n,k,gelu,timing,scale=1.0):
    print(f"\nCASE M={m} N={n} K={k} GELU={gelu} scale={scale}",flush=True)
    x=torch.randn((m,k),device="cuda",dtype=torch.float16)*scale
    w=(torch.randn((k,n),device="cuda",dtype=torch.float16)/math.sqrt(k)).contiguous().t()
    def stock():
        y=F.linear(x,w)
        return F.gelu(y,approximate="none") if gelu else y
    ref=stock()
    rows=torch.linspace(0,m-1,min(m,16),device="cuda").long()
    # Check sampled rows against FP32 GPU matmul with FP16 rounding.
    # Small cases additionally use an independent FP64 host oracle.
    f32=F.linear(x.index_select(0,rows).float(),w.float()).half()
    oracle=F.gelu(f32,approximate="none").float() if gelu else f32.float()
    if not timing:
        cpu=F.linear(x.index_select(0,rows).cpu().double(),w.cpu().double()).half().float()
        if gelu:
            cpu=F.gelu(cpu,approximate="none").half().float()
        torch.testing.assert_close(oracle.cpu(),cpu,rtol=.008,atol=.005)
    compare(ref,ref,rows,oracle,"rocBLAS")
    candidates={"rocBLAS":stock}
    for i,name in enumerate(TILES):
        if i not in SURVIVORS:
            continue
        f=lambda i=i:call(fn,x,w,i,gelu)
        try:
            compare(f(),ref,rows,oracle,name)
        except AssertionError as e:
            print("REJECT",name,str(e)[:230],flush=True)
            SURVIVORS.discard(i)
            continue
        candidates[name]=f
    torch.cuda.synchronize()
    if not timing:
        if len(candidates)==1:
            raise RuntimeError("No custom tile passed the correctness gate")
        return
    del ref,f32,oracle
    vals={name:[] for name in candidates}
    order=list(candidates)
    for r in range(3):
        for name in order[r%len(order):]+order[:r%len(order)]:
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(2):
                y=candidates[name]()
                del y
            end.record()
            end.synchronize()
            vals[name].append(start.elapsed_time(end)/2)
    med={name:statistics.median(v) for name,v in vals.items()}
    base=med["rocBLAS"]
    for name,ms in med.items():
        print(f"  {name:18s} {ms:8.3f} ms | {base/ms:6.3f}x | {2*m*n*k/(ms*1e9):6.2f} TFLOPS | range {min(vals[name]):.3f}-{max(vals[name]):.3f}",flush=True)
    winner=min(med,key=med.get)
    print("WINNER:",winner)
    print(f"30-step isolated projection saving (28 blocks, 2 CFG passes): {(base-med[winner])*28*60/1000:.3f}s")
    print("Not a measured end-to-end change.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens",type=int,choices=(4070,4941),default=4941)
    p.add_argument("--op",choices=("all","expand","contract","proj"),default="all")
    args=p.parse_args()
    fn=setup()
    torch.manual_seed(621)
    # Tail M and tail N: the last tile must not read/write beyond the allocations.
    case(fn,129,136,128,False,False)
    case(fn,67,72,256,True,False,scale=3.0)
    if args.op in ("all","expand"):
        case(fn,args.tokens,8192,2048,False,True)
        case(fn,args.tokens,8192,2048,True,True)
    if args.op in ("all","contract"):
        case(fn,args.tokens,2048,8192,False,True)
    if args.op in ("all","proj"):
        case(fn,args.tokens,2048,2048,False,True)
    print("SURVIVING:",[TILES[i] for i in sorted(SURVIVORS)])
    print("\nCOMPLETE -- no ComfyUI files changed")

if __name__=="__main__":
    main()
