"""Isolated correctness and small event-timed comparison; no ComfyUI changes."""
import statistics
import torch
import torch.nn.functional as F
from adaln_bridge import fused, load_kernel, supported

@torch.inference_mode()
def main():
    print("Torch:", torch.__version__, "HIP:", torch.version.hip, "GPU:", torch.cuda.get_device_name(0))
    load_kernel()
    torch.manual_seed(12345)
    def check(shape, mode, timed=False):
        b,t,h,w,d = shape
        x = torch.randn(shape, dtype=torch.float32, device="cuda")
        if mode == "large": x = x * 100 + 4096
        if mode == "constant": x.fill_(17.0)
        if mode == "near_constant": x = x * 0.02 + 32
        # Real AdaLN scale/shift are strided views into a 3D-wide chunk.
        mods = torch.randn((b,t,3*d), device="cuda", dtype=torch.float16)*0.4
        shift, scale, _ = mods.chunk(3,-1)
        scale = scale[:,:,None,None,:]
        shift = shift[:,:,None,None,:]
        def reference():
            return (F.layer_norm(x,(d,),eps=1e-6)*(1+scale)+shift).to(torch.float16)
        ref = reference()
        print(f"CASE {shape} {mode} strides scale={scale.stride()}")
        for threads in (128,256):
            result = fused(x,scale,shift,threads=threads)
            torch.cuda.synchronize()
            diff = (result.float()-ref.float()).abs()
            print(f"  {threads}: max={diff.max().item():.6g} mean={diff.mean().item():.6g} finite={bool(result.isfinite().all())}")
            # Parallel LayerNorm uses a different reduction order from ATen.
            torch.testing.assert_close(result,ref,rtol=0.003,atol=0.004)
        if timed:
            def time(fn):
                fn(); torch.cuda.synchronize()
                values=[]
                for _ in range(3):
                    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    a.record()
                    for _ in range(5): fn()
                    b.record(); b.synchronize()
                    values.append(a.elapsed_time(b)/5)
                return statistics.median(values), min(values), max(values)
            base=time(reference)
            print(f"  PyTorch {base[0]:.3f} ms [{base[1]:.3f}-{base[2]:.3f}]")
            for threads in (128,256):
                val=time(lambda: fused(x,scale,shift,threads=threads))
                print(f"  fused {threads}: {val[0]:.3f} ms | {base[0]/val[0]:.3f}x | [{val[1]:.3f}-{val[2]:.3f}]")
    for shape,mode in [((1,1,5,7,2048),"normal"),((2,2,3,5,2048),"normal"),
                       ((1,1,3,5,2048),"large"),((1,1,3,5,2048),"constant"),
                       ((1,1,3,5,2048),"near_constant")]:
        check(shape,mode)
    check((1,1,55,74,2048),"normal",True) # 4070
    check((1,1,61,81,2048),"normal",True) # 4941
    print("COMPLETE -- no ComfyUI files changed")
if __name__ == "__main__":
    main()
