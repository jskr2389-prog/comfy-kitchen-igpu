# gfx1030 AdaLN v1 experiment

Independent of FlashAttention v2 / LSE v3 / tile v4 / long-KV v5. No change to those kernels, CK weight layout, SnapRef or LLLite. Targets the three non-affine LayerNorm + modulation sequences per Cosmos/Anima block only when running Anima on a gfx1030 ROCm device.

FP32 residual input and normalization/variance, FP16 scale+shift with FP16 rounding of `1 + scale`, FP32 multiply/add (no contraction), FP16 destination for the existing compute-dtype conversion. No approximate attention, layer skipping, step skipping, cached denoised results or quantization. Reduction order differs from ATen; correctness must be verified on the GPU.

## Test package

Extract this artifact into `test_packages/gfx1030_adaln_v1` under the portable root. No ComfyUI changes during benchmarking. After hardware stability has been established:
   
    & ".\python_embeded\python.exe" ".\test_packages\gfx1030_adaln_v1\bench_adaln_v1.py"

Expect ALL numerical checks to pass before considering integration. Compare PyTorch vs 128/256 thread kernels for the actual 4070/4941 token sizes. Choose based on timings, not presumed theoretical gains.

## Optional runtime test, after GPU correctness and stability

    & ".\python_embeded\python.exe" ".\test_packages\gfx1030_adaln_v1\install_adaln_v1.py" --install
    $env:RDNA2_ADALN_V1="1"
    $env:RDNA2_ADALN_THREADS="256"
    .\run_amd_gpu_gfx1030.bat

Use 128 instead if faster for your sequence length. Installed startup node is disabled unless the flag is set. It verifies the exact `Block.forward` source at ComfyUI revision 908b255d before modifying the in-memory function, preserving all block operations and patch hooks outside the local modulation function. Unsupported dtype/shape/device/training/LayerNorm hooks fall back. Only within Anima.forward. No source file replacements. Restart with `$env:RDNA2_ADALN_V1="0"` to disable, or `--uninstall` to remove the startup node.

Compare same model, workflow, seed, step count, resolution, LoRA/adapter state and GPU power settings against existing results. Initial Aesthetic 20-step warm mean 35.88 s and 30-step 53.93 s, with CK + Flash v2, on power-limited hardware. Do not interpret a faster microbenchmark as end-to-end gain. Check output image quality and fallback statistics.
