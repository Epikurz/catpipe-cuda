// One warp per edge. Retain Gaussian values for the radial MLP and its VJP.
#include <cuda_runtime.h>
#include <math_constants.h>

template<bool Backward>
__global__ void radial_kernel(int n, int width, float coeff, float cutoff,
                              const float3 *xyz, const bool *valid, const float *offset,
                              float *basis, float *factor, const float *dbasis,
                              const float *dfactor, float3 *grad) {
    int edge = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (edge >= n) return;
    int lane = threadIdx.x % 32;
    float3 v = xyz[edge];
    float r = sqrtf(__fmul_rn(v.x,v.x) + __fmul_rn(v.y,v.y) + __fmul_rn(v.z,v.z));
    size_t start = size_t(edge) * width;
    float sum = 0.f;
    for (int j=lane; j<width; j+=32) {
        float delta = r - offset[j];
        if constexpr (Backward) {
            sum += dbasis[start+j] * basis[start+j] * (2.f*coeff*delta);
        } else {
            basis[start+j] = expf((delta*delta)*coeff);
        }
    }
    if constexpr (Backward) {
        for (int step=16; step>0; step/=2)
            sum += __shfl_down_sync(0xffffffff, sum, step);
    }
    if (lane == 0) {
        bool active = valid[edge] && r < cutoff;
        float angle = (r*CUDART_PI_F)/cutoff;
        if constexpr (Backward) {
            if (active) sum -= dfactor[edge]*0.5f*sinf(angle)*(CUDART_PI_F/cutoff);
            float scale = r > 0.f ? sum/r : 0.f;
            grad[edge] = make_float3(scale*v.x, scale*v.y, scale*v.z);
        } else {
            factor[edge] = active ? 0.5f*(1.f+cosf(angle)) : 0.f;
        }
    }
}

extern "C" int radial(cudaStream_t stream, int n, int width, float coeff, float cutoff,
                      const float3 *xyz, const bool *valid, const float *offset,
                      float *basis, float *factor, const float *dbasis,
                      const float *dfactor, float3 *grad) {
    if (!n) return 0;
    int blocks = (n-1)/4+1;
    if (grad)
        radial_kernel<true><<<blocks,128,0,stream>>>(n,width,coeff,cutoff,xyz,valid,offset,
                                                     basis,nullptr,dbasis,dfactor,grad);
    else
        radial_kernel<false><<<blocks,128,0,stream>>>(n,width,coeff,cutoff,xyz,valid,offset,
                                                      basis,factor,nullptr,nullptr,nullptr);
    return cudaGetLastError();
}

// Apply the cutoff and repack [edge, layer, channel] for independent layer use.
// Backward writes the radial network's original layout directly.
template<bool Backward>
__global__ void weight_kernel(int n, int layers, int dim, const float *features,
                              const float *factor, float *packed, float *dfeatures,
                              float *dfactor) {
    int edge = blockIdx.x;
    int lane = threadIdx.x;
    int width = layers*dim;
    float total = 0.f;
    for (int j=lane; j<width; j+=blockDim.x) {
        size_t src = size_t(edge)*width+j;
        size_t dest = (size_t(j/dim)*n+edge)*dim+j%dim;
        if constexpr (Backward) {
            dfeatures[src] = packed[dest]*factor[edge];
            total += features[src]*packed[dest];
        } else {
            packed[dest] = features[src]*factor[edge];
        }
    }
    if constexpr (Backward) {
        __shared__ float partial[4];
        for (int step=16; step>0; step/=2)
            total += __shfl_down_sync(0xffffffff,total,step);
        if (lane%32==0) partial[lane/32] = total;
        __syncthreads();
        if (!lane) dfactor[edge] = (partial[0]+partial[1])+(partial[2]+partial[3]);
    }
}

extern "C" int weight(cudaStream_t stream, int n, int layers, int dim,
                      const float *features, const float *factor, float *packed,
                      float *dfeatures, float *dfactor) {
    if (!n) return 0;
    if (dfeatures)
        weight_kernel<true><<<n,128,0,stream>>>(n,layers,dim,features,factor,packed,dfeatures,dfactor);
    else
        weight_kernel<false><<<n,128,0,stream>>>(n,layers,dim,features,factor,packed,nullptr,nullptr);
    return cudaGetLastError();
}

// Optional Hermite table for frozen radial networks. One block per edge.
template<bool Backward>
__global__ void spline_kernel(int bins, int layers, int dim, float cutoff,
                              const float3 *xyz, const bool *valid, const float4 *table,
                              float *packed, float3 *grad) {
    int edge = blockIdx.x, lane = threadIdx.x;
    float3 v = xyz[edge];
    float r = sqrtf(__fmul_rn(v.x,v.x) + __fmul_rn(v.y,v.y) + __fmul_rn(v.z,v.z));
    bool active = valid[edge] && r < cutoff;
    float h = cutoff/bins;
    int bin = active ? min(int(r/h),bins-1) : 0;
    float t = (r - bin*h)/h;
    float sum = 0.f;
    int width = layers*dim;
    for (int j=lane; j<width; j+=blockDim.x) {
        size_t k = (size_t(j/dim)*gridDim.x+edge)*dim+j%dim;
        if (active) {
            float4 c = table[size_t(bin)*width+j];
            if constexpr (Backward)
                sum += packed[k]*((3*c.w*t+2*c.z)*t+c.y);
            else
                packed[k] = ((c.w*t+c.z)*t+c.y)*t+c.x;
        } else if constexpr (!Backward) {
            packed[k] = 0.f;
        }
    }
    if constexpr (Backward) {
        __shared__ float partial[4];
        for (int step=16; step>0; step/=2)
            sum += __shfl_down_sync(0xffffffff,sum,step);
        if (lane%32==0) partial[lane/32] = sum;
        __syncthreads();
        if (!lane) {
            float g = (partial[0]+partial[1])+(partial[2]+partial[3]);
            float scale = active && r>0.f ? g/(h*r) : 0.f;
            grad[edge] = make_float3(scale*v.x,scale*v.y,scale*v.z);
        }
    }
}

extern "C" int spline(cudaStream_t stream, int n, int bins, int layers, int dim, float cutoff,
                      const float3 *xyz, const bool *valid, const float4 *table,
                      float *packed, float3 *grad) {
    if (!n) return 0;
    if (grad)
        spline_kernel<true><<<n,128,0,stream>>>(bins,layers,dim,cutoff,xyz,valid,table,packed,grad);
    else
        spline_kernel<false><<<n,128,0,stream>>>(bins,layers,dim,cutoff,xyz,valid,table,packed,nullptr);
    return cudaGetLastError();
}
