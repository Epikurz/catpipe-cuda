#include <cuda_runtime.h>
#include <stdint.h>

// One block per atom, no cross-frame pairs. For a sub-0.5 A contact the
// fractional image is unique when the periodic face spacings exceed 1 A.
__global__ void closest(int n, const float3* x, const int64_t* system,
                        const int64_t* ptr, const float* cell, const float* inv,
                        float* minimum) {
    int i = blockIdx.x;
    if (i >= n) return;
    int s = system[i];
    const float *c = cell + 9*s, *v = inv + 9*s;
    float3 a = x[i];
    float best = INFINITY;
    for (int j = i+1+threadIdx.x; j < ptr[s+1]; j += blockDim.x) {
        float3 b = x[j];
        float dx = a.x-b.x, dy = a.y-b.y, dz = a.z-b.z;
        float u = nearbyintf(dx*v[0]+dy*v[3]+dz*v[6]);
        float w = nearbyintf(dx*v[1]+dy*v[4]+dz*v[7]);
        float t = nearbyintf(dx*v[2]+dy*v[5]+dz*v[8]);
        dx -= u*c[0]+w*c[3]+t*c[6];
        dy -= u*c[1]+w*c[4]+t*c[7];
        dz -= u*c[2]+w*c[5]+t*c[8];
        best = fminf(best, dx*dx+dy*dy+dz*dz);
    }
    for (int k=16; k; k/=2) best = fminf(best,__shfl_down_sync(0xffffffff,best,k));
    if (!threadIdx.x) atomicMin((unsigned int*)(minimum+s),__float_as_uint(best));
}

extern "C" int fs_guard(cudaStream_t stream, int n, const float3* x,
                         const int64_t* system, const int64_t* ptr,
                         const float* cell, const float* inv, float* minimum) {
    closest<<<n,32,0,stream>>>(n,x,system,ptr,cell,inv,minimum);
    return cudaGetLastError();
}
