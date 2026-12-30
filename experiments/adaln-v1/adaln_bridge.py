"""Experimental gfx1030 fused AdaLN. No persistent GPU cache."""
import ctypes
import os
from pathlib import Path
import torch

_DLL = _FN = None
_DIRS = []
_GPU_OK = {}
_ROOT = Path(__file__).resolve().parents[2]

def load_kernel(root=None):
    global _DLL, _FN
    if _FN is not None:
        return _FN
    if root is None:
        root = _ROOT
    for rel in ("python_embeded/Lib/site-packages/_rocm_sdk_core/bin",
                "python_embeded/Lib/site-packages/_rocm_sdk_libraries/bin",
                "python_embeded/Lib/site-packages/torch/lib"):
        p = Path(root) / rel
        if p.is_dir():
            _DIRS.append(os.add_dll_directory(str(p.resolve())))
    _DLL = ctypes.CDLL(str(Path(__file__).with_name("gfx1030_adaln_v1.dll").resolve()))
    _FN = _DLL.gfx1030_adaln_fp32_fp16_v1
    _FN.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*4 + [ctypes.c_int64]*4 + [
        ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
    _FN.restype = ctypes.c_int
    return _FN

def supported(x, scale, shift):
    if (type(x) is not torch.Tensor or type(scale) is not torch.Tensor or type(shift) is not torch.Tensor
            or x.ndim != 5 or x.shape[-1] != 2048 or x.dtype != torch.float32
            or x.device.type != "cuda" or not x.is_contiguous()
            or not torch.version.hip or x.numel() == 0):
        return False
    b,t,_,_,d = x.shape
    for p in (scale, shift):
        if (p.device != x.device or p.dtype != torch.float16 or
            tuple(p.shape) != (b,t,1,1,d) or p.stride(-1) != 1):
            return False
    if x.device not in _GPU_OK:
        _GPU_OK[x.device] = torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0] == "gfx1030"
    return _GPU_OK[x.device]

def fused(x, scale, shift, eps=1e-6, threads=256):
    if not supported(x, scale, shift):
        raise ValueError("Unsupported AdaLN layout/device/dtypes")
    f = load_kernel()
    b,t,h,w,d = x.shape
    out = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    with torch.cuda.device(x.device):
        rc = f(x.data_ptr(), scale.data_ptr(), shift.data_ptr(), out.data_ptr(),
               b,t,h*w,d,scale.stride(0),scale.stride(1),shift.stride(0),shift.stride(1),
               float(eps),int(threads),torch.cuda.current_stream(x.device).cuda_stream)
    if rc:
        raise RuntimeError(f"gfx1030 fused AdaLN HIP launch status {rc}")
    return out
