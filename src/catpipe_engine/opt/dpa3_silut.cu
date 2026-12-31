// Inference-only SiLU with a C1 tangent-matched tanh tail.
// Cache dy/dx in the forward pass for force backpropagation.
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void silut_kernel(const float* x, float* out, float* derivative,
                             int64_t n, float threshold, float slope, float offset) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i], y, dy;
    if (v >= threshold) {
        float t = tanhf((v - threshold) * slope);
        y = t + offset;
        dy = slope * (1.f - t * t);
    } else {
        float s = 1.f / (1.f + expf(-v));
        y = v * s;
        dy = s * (1.f + v * (1.f - s));
    }
    out[i] = y;
    if (derivative) derivative[i] = dy;
}

extern "C" int dpa3_silut(const float* x, float* out, float* derivative,
                           int64_t n, float threshold, float slope, float offset,
                           cudaStream_t stream) {
    if (!n) return 0;
    silut_kernel<<<(n+255)/256,256,0,stream>>>(x,out,derivative,n,threshold,slope,offset);
    return cudaGetLastError();
}
