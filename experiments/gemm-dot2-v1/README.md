# gfx1030 FP16 dot2 GEMM v1 — experiment only
Independent DLL. It does not modify ComfyUI, the ROCm installation, or model files.
The input is FP16, existing K-major FP16 weights are consumed directly, and
the dot-product accumulation is FP32. Five register/LDS tile geometries are
compared, with an optional fused exact-erf GELU epilogue that preserves the
intermediate FP16 rounding. No quantization, approximate GEMM, or changes to
sampler step counts.

Download the CI artifact `gfx1030_gemm_v1`, unpack its contents to
`test_packages/gfx1030_gemm_v1` under the existing portable directory.
With ComfyUI stopped, run:

```powershell
& ".\python_embeded\python.exe" ".\test_packages\gfx1030_gemm_v1\bench_gfx1030_gemm_v1.py"
```

Use `--op expand`, `--op contract`, or `--op proj` to scope the test, and
`--tokens 4070` for the other observed resolution. These are short isolated
tests, not end-to-end timings. Do not run if the GPU/eGPU is unstable.
A build on the GitHub runner only establishes compilation, not GPU correctness
or speed. If no variant wins against rocBLAS outside timing variance,
do not integrate this experiment.
