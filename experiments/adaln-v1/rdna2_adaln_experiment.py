"""Opt-in Anima-only runtime experiment; does not modify ComfyUI core files."""
import os
import inspect
import hashlib
import textwrap
import importlib.util
from pathlib import Path
from contextvars import ContextVar
from collections import Counter
import atexit
import functools

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
_EXPECTED = "17b169e1ddebb74493472fbb99de21699e0d82b845a5b856b37710bc628a4a76"
_ACTIVE = ContextVar("gfx1030_adaln_active", default=False)
_STATS = Counter()
_OLD = """    def _fn(_x_B_T_H_W_D, _norm_layer, _scale_B_T_1_1_D, _shift_B_T_1_1_D):
        return _norm_layer(_x_B_T_H_W_D) * (1 + _scale_B_T_1_1_D) + _shift_B_T_1_1_D
"""
_NEW = """    def _fn(_x_B_T_H_W_D, _norm_layer, _scale_B_T_1_1_D, _shift_B_T_1_1_D):
        return _gfx1030_adaln_v1_dispatch(_x_B_T_H_W_D, _norm_layer, _scale_B_T_1_1_D, _shift_B_T_1_1_D, compute_dtype)
"""

def patch_source(src):
    src = textwrap.dedent(src).rstrip()
    if hashlib.sha256(src.encode()).hexdigest() != _EXPECTED or src.count(_OLD) != 1:
        raise ValueError("unsupported Block.forward source; no patch applied")
    return src.replace(_OLD, _NEW, 1)

def install():
    import torch
    import comfy.ops
    from comfy.ldm.anima.model import Anima
    from comfy.ldm.cosmos import predict2

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("ROCm GPU required")
    old_block = predict2.Block.forward
    old_anima = Anima.forward
    src = patch_source(inspect.getsource(old_block))
    root = Path(__file__).resolve().parents[2]
    helper = root / "test_packages/gfx1030_adaln_v1/adaln_bridge.py"
    spec = importlib.util.spec_from_file_location("_gfx1030_adaln_bridge_v1", helper)
    if spec is None or spec.loader is None:
        raise RuntimeError("AdaLN bridge not found")
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    bridge.load_kernel(root)
    threads = int(os.getenv("RDNA2_ADALN_THREADS","256"))
    if threads not in (128,256):
        raise ValueError("RDNA2_ADALN_THREADS must be 128 or 256")

    def dispatch(x,norm,scale,shift,dtype):
        def fallback():
            if _ACTIVE.get():
                _STATS["fallback"] += 1
            return norm(x)*(1+scale)+shift
        if (not _ACTIVE.get() or torch.is_grad_enabled() or torch.compiler.is_compiling()
                or torch.is_autocast_enabled("cuda") or dtype != torch.float16
                or type(norm) not in (torch.nn.LayerNorm, comfy.ops.disable_weight_init.LayerNorm,
                                     comfy.ops.manual_cast.LayerNorm)
                or norm.training or norm.elementwise_affine
                or norm.weight is not None or norm.bias is not None
                or tuple(norm.normalized_shape) != (2048,)
                or abs(norm.eps-1e-6)>1e-12
                or norm._forward_hooks or norm._forward_pre_hooks or norm._backward_hooks
                or getattr(norm,"weight_function",[]) or getattr(norm,"bias_function",[])
                or not bridge.supported(x,scale,shift)):
            return fallback()
        # Preserve ComfyUI's cancellation checkpoint.
        comfy.ops.run_every_op()
        out = bridge.fused(x,scale,shift,eps=norm.eps,threads=threads)
        _STATS["fused"] += 1
        if _STATS["fused"] == 1:
            print(f"[RDNA2 AdaLN v1] active shape={tuple(x.shape)} threads={threads}")
        return out

    @functools.wraps(old_anima)
    def anima_forward(*args,**kwargs):
        token = _ACTIVE.set(True)
        try:
            return old_anima(*args,**kwargs)
        finally:
            _ACTIVE.reset(token)

    g = vars(predict2)
    name = "_gfx1030_adaln_v1_dispatch"
    if name in g:
        raise RuntimeError("AdaLN already patched")
    g[name] = dispatch
    try:
        loc = {}
        exec(compile(src, "<gfx1030-adaln-v1>", "exec"),g,loc)
        new_block = loc["forward"]
        functools.update_wrapper(new_block,old_block)
        predict2.Block.forward = new_block
        Anima.forward = anima_forward
    except Exception:
        predict2.Block.forward = old_block
        Anima.forward = old_anima
        g.pop(name,None)
        raise
    print("[RDNA2 AdaLN v1] Anima-only runtime patch enabled; FP32 residual path preserved")
    atexit.register(lambda: print(f"[RDNA2 AdaLN v1] fused={_STATS['fused']} fallback={_STATS['fallback']}"))

if os.getenv("RDNA2_ADALN_V1","0") == "1":
    try:
        install()
    except Exception as exc:
        print(f"[RDNA2 AdaLN v1] disabled: {exc}")
