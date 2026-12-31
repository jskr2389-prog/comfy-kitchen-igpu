// Experimental RDNA2 FP16 GEMM. Original implementation.
// A[M,K] row-major, B[K,N] row-major (PyTorch weight[N,K] K-major),
// D[M,N] row-major. Accumulate packed half dot products in FP32.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>

typedef _Float16 half2v __attribute__((ext_vector_type(2)));
typedef _Float16 half8v __attribute__((ext_vector_type(8)));

template<int BM, int BN, int BK, bool GELU>
__global__ __launch_bounds__(256)
void gemm(const _Float16* __restrict__ a, const _Float16* __restrict__ b,
          _Float16* __restrict__ out, int M, int N, int K) {
    constexpr int TM=BM/16, TN=BN/16, KP=BK/2;
    static_assert(BM%16==0 && BN%32==0 && BK%8==0 && TN%2==0);
    __shared__ half2v as[KP][BM];
    __shared__ half2v bs[KP][BN];
    const int t=threadIdx.x, tx=t&15, ty=t>>4;
    const int m0=blockIdx.y*BM, n0=blockIdx.x*BN;
    float acc[TM][TN];
    #pragma unroll
    for(int i=0;i<TM;i++)
        #pragma unroll
        for(int j=0;j<TN;j++) acc[i][j]=0.0f;

    for(int k0=0;k0<K;k0+=BK) {
        // A: vector loads along K, then transpose into LDS. M tail is zero-padded.
        #pragma unroll
        for(int e=t;e<BM*(BK/8);e+=256) {
            const int row=e/(BK/8), dg=e%(BK/8);
            half8v v={0,0,0,0,0,0,0,0};
            if(m0+row<M)
                v=*reinterpret_cast<const half8v*>(a+(int64_t)(m0+row)*K+k0+dg*8);
            #pragma unroll
            for(int d=0;d<4;d++){
                int kp=dg*4+d;
                as[kp][row^(kp&15)]=half2v{v[2*d],v[2*d+1]};
            }
        }
        // B: two adjacent K rows, contiguous vector loads along N.
        #pragma unroll
        for(int e=t;e<KP*(BN/8);e+=256){
            const int kp=e/(BN/8), col=(e%(BN/8))*8;
            half8v lo={0,0,0,0,0,0,0,0}, hi={0,0,0,0,0,0,0,0};
            if(n0+col<N){
                lo=*reinterpret_cast<const half8v*>(b+(int64_t)(k0+2*kp)*N+n0+col);
                hi=*reinterpret_cast<const half8v*>(b+(int64_t)(k0+2*kp+1)*N+n0+col);
            }
            #pragma unroll
            for(int d=0;d<8;d++)
                bs[kp][(col+d)^(kp&15)]=half2v{lo[d],hi[d]};
        }
        __syncthreads();

        #pragma unroll 4
        for(int kp=0;kp<KP;kp++){
            half2v av[TM], bv[TN];
            #pragma unroll
            for(int i=0;i<TM;i++)
                av[i]=as[kp][(ty+i*16)^(kp&15)];
            #pragma unroll
            for(int j=0;j<TN;j++)
                bv[j]=bs[kp][((j/2)*32+2*tx+(j&1))^(kp&15)];
            #pragma unroll
            for(int i=0;i<TM;i++)
                #pragma unroll
                for(int j=0;j<TN;j++)
                    acc[i][j]=__builtin_amdgcn_fdot2(av[i],bv[j],acc[i][j],false);
        }
        // No thread may overwrite shared staging data while another wave reads it.
        __syncthreads();
    }

    #pragma unroll
    for(int i=0;i<TM;i++){
        int row=m0+ty+i*16;
        if(row<M){
            #pragma unroll
            for(int j=0;j<TN;j+=2){
                int col=n0+(j/2)*32+2*tx;
                if(col<N){
                    _Float16 r0=(_Float16)acc[i][j], r1=(_Float16)acc[i][j+1];
                    if constexpr(GELU){
                        // Preserve FP16 intermediate rounding before exact (erf) GELU.
                        float f0=(float)r0, f1=(float)r1;
                        r0=(_Float16)(0.5f*f0*(1.0f+erff(f0*0.7071067811865475f)));
                        r1=(_Float16)(0.5f*f1*(1.0f+erff(f1*0.7071067811865475f)));
                    }
                    *reinterpret_cast<half2v*>(out+(int64_t)row*N+col)=half2v{r0,r1};
                }
            }
        }
    }
}

template<int BM, int BN, int BK>
static int launch(const _Float16* a,const _Float16* b,_Float16* d,int m,int n,int k,
                  bool gelu,hipStream_t stream){
    dim3 blocks((n+BN-1)/BN,(m+BM-1)/BM), threads(256);
    if(gelu)
        gemm<BM,BN,BK,true><<<blocks,threads,0,stream>>>(a,b,d,m,n,k);
    else
        gemm<BM,BN,BK,false><<<blocks,threads,0,stream>>>(a,b,d,m,n,k);
    return static_cast<int>(hipGetLastError());
}

static bool aligned16(const void* p){return p && (reinterpret_cast<uintptr_t>(p)&15u)==0;}
extern "C" __declspec(dllexport) int gfx1030_gemm_fp16_v1(
        const void* a,const void* b,void* out,int m,int n,int k,
        int variant,int gelu,void* stream) {
    if(!aligned16(a)||!aligned16(b)||!aligned16(out)||
       m<=0||n<=0||k<=0||m>32768||n>16384||k>16384||
       n%8||k%64||variant<0||variant>4||gelu<0||gelu>1||
       a==out||b==out)
        return static_cast<int>(hipErrorInvalidValue);
    const auto A=static_cast<const _Float16*>(a);
    const auto B=static_cast<const _Float16*>(b);
    auto D=static_cast<_Float16*>(out);
    auto st=reinterpret_cast<hipStream_t>(stream);
    switch(variant){
        case 0:return launch<64,64,64>(A,B,D,m,n,k,gelu,st);
        case 1:return launch<128,64,32>(A,B,D,m,n,k,gelu,st);
        case 2:return launch<64,128,32>(A,B,D,m,n,k,gelu,st);
        case 3:return launch<128,128,32>(A,B,D,m,n,k,gelu,st);
        case 4:return launch<128,128,64>(A,B,D,m,n,k,gelu,st);
    }
    return static_cast<int>(hipErrorInvalidValue);
}
