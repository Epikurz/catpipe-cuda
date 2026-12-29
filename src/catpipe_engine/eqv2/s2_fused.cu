// Inference only. Each compiled library specializes one harmonic layout.
// The two grid maps each factor into [latitude, coefficient] and
// [longitude, signed order]. Keep all intermediate samples in registers.
#include <cuda_runtime.h>

namespace {
constexpr int L = EQ_LMAX, A = EQ_MMAX, N = 18;
static_assert((L==4 && A==2) || (L==6 && (A==2 || A==3)));
constexpr int H = (L+1)*(L+1), K = H-(L-A)*(L-A+1);
static_assert(K == EQ_COEFFICIENTS, "Python and CUDA layouts disagree");
constexpr int M = 2*A+1, W = N*(K+M);
__device__ constexpr int order(int i) {
    // Reduced l-major layout: signed orders clipped to [-A, A].
    if (i>=A*A) return (i-A*A)%M;
    int l = i==0 ? 0 : i<4 ? 1 : 2;
    return i-l*(l+1)+A;
}
__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ void activate(const float* w, const float* input, float* sum) {
    #pragma unroll 1
    for (int b = 0; b < N; ++b) {
        float coeff[M] = {}, projected[M] = {};
        #pragma unroll
        for (int i = 0; i < K; ++i)
            coeff[order(i)] += w[b*K+i] * input[i];
        #pragma unroll 3
        for (int a = 0; a < N; ++a) {
            float v = 0.0f;
            #pragma unroll
            for (int j = 0; j < M; ++j)
                v += w[N*K+a*M+j] * coeff[j];
            float y = silu(v);
            #pragma unroll
            for (int j = 0; j < M; ++j)
                projected[j] += w[W+N*K+a*M+j] * y;
        }
        // Separable activation overwrites the l=0 component with the gate.
        #pragma unroll
        for (int i = 1; i < K; ++i)
            sum[i] += w[W+b*K+i] * projected[order(i)];
    }
}

__global__ void fused(const float* __restrict__ gates, const float* __restrict__ x,
                      const float* __restrict__ weights, float* __restrict__ out,
                      int count, int c, int gate_stride, int xk, int xc) {
    __shared__ float w[2 * W];
    for (int k = threadIdx.x; k < 2 * W; k += blockDim.x)
        w[k] = weights[k];
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    int edge = idx / c, ch = idx % c;
    x += edge * K * c + ch * xc;
    out += edge * K * c + ch;
    float input[K], sum[K] = {};
    #pragma unroll
    for (int i = 0; i < K; ++i) input[i] = x[i * xk];

    activate(w,input,sum);
    out[0] = silu(gates[edge * gate_stride + ch]);
    #pragma unroll
    for (int i = 1; i < K; ++i) out[i*c] = sum[i];
}
}
extern "C" int eq_s2(const float *gates, const float *x, const float *weights,
                     float *out, int count, int c, int gs, int xk, int xc,
                     cudaStream_t stream) {
    fused<<<(count + 127) / 128, 128, 0, stream>>>(
        gates, x, weights, out, count, c, gs, xk, xc);
    return cudaGetLastError();
}
