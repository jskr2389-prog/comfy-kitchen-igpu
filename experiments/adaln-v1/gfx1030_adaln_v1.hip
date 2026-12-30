// Original experimental fused LayerNorm + modulation + FP16 output.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

template<int N>
__device__ __forceinline__ float block_sum(float v, float* shared) {
    const int lane = threadIdx.x % warpSize;
    const int wave = threadIdx.x / warpSize;
    for (int off = warpSize / 2; off > 0; off /= 2)
        v += __shfl_down(v, off, warpSize);
    if (lane == 0) shared[wave] = v;
    __syncthreads();
    if (wave == 0) {
        v = lane < N / warpSize ? shared[lane] : 0.0f;
        for (int off = warpSize / 2; off > 0; off /= 2)
            v += __shfl_down(v, off, warpSize);
        if (lane == 0) shared[0] = v;
    }
    __syncthreads();
    return shared[0];
}

template<int N>
__global__ __launch_bounds__(N)
void fused_adaln(const float* x, const _Float16* scale, const _Float16* shift,
                 _Float16* out, int t_count, int spatial, int64_t sb, int64_t st,
                 int64_t hb, int64_t ht, float eps) {
    constexpr int D = 2048;
    const int row = blockIdx.x;
    const int bt = row / spatial, b = bt / t_count, t = bt % t_count;
    const int64_t base = int64_t(row) * D;
    const _Float16* s = scale + int64_t(b)*sb + int64_t(t)*st;
    const _Float16* h = shift + int64_t(b)*hb + int64_t(t)*ht;
    __shared__ float sum_buf[32], var_buf[32];
    const float origin = x[base];
    float a[D/N], sum = 0.0f;
    #pragma unroll
    for (int j=0; j<D/N; ++j) {
        a[j] = x[base + threadIdx.x + j*N];
        sum += a[j] - origin;
    }
    const float mean = origin + block_sum<N>(sum, sum_buf) * (1.0f/D);
    float ss = 0.0f;
    #pragma unroll
    for (int j=0; j<D/N; ++j) {
        a[j] -= mean;
        ss += a[j]*a[j];
    }
    const float inv = rsqrtf(block_sum<N>(ss, var_buf)*(1.0f/D) + eps);
    #pragma unroll
    for (int j=0; j<D/N; ++j) {
        int d = threadIdx.x + j*N;
        // PyTorch computes (1 + scale) in FP16, then promotes to FP32
        // for multiplication with the FP32 normalized residual and adds FP32 shift.
        const float gain = float(_Float16(1.0f + float(s[d])));
        const float norm = a[j]*inv;
        const float mod = norm*gain + float(h[d]);
        out[base+d] = _Float16(mod);
    }
}

extern "C" __declspec(dllexport) int gfx1030_adaln_fp32_fp16_v1(
    const void* x, const void* s, const void* h, void* y,
    int b, int t, int spatial, int d, int64_t sb, int64_t st, int64_t hb, int64_t ht,
    float eps, int threads, void* stream) {
    if (!x || !s || !h || !y || b<1 || t<1 || spatial<1 || d!=2048 ||
        sb<0 || st<0 || hb<0 || ht<0 || !(eps>0.0f) || !std::isfinite(eps) ||
        int64_t(b)*t*spatial > 2147483647LL || (threads!=128 && threads!=256))
        return static_cast<int>(hipErrorInvalidValue);
    auto q = reinterpret_cast<hipStream_t>(stream);
    const auto rows = static_cast<unsigned>(int64_t(b)*t*spatial);
    if (threads==128)
        fused_adaln<128><<<rows,128,0,q>>>(static_cast<const float*>(x), static_cast<const _Float16*>(s),
            static_cast<const _Float16*>(h), static_cast<_Float16*>(y), t, spatial, sb, st, hb, ht, eps);
    else
        fused_adaln<256><<<rows,256,0,q>>>(static_cast<const float*>(x), static_cast<const _Float16*>(s),
            static_cast<const _Float16*>(h), static_cast<_Float16*>(y), t, spatial, sb, st, hb, ht, eps);
    return static_cast<int>(hipGetLastError());
}
