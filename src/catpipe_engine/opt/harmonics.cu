// Real, integral-normalized spherical harmonics in e3nn order.
// Recompute the derivative in registers instead of storing a per-edge Jacobian.
#include <cuda_runtime.h>
#include <cmath>
#include <type_traits>

struct Dual {
    float v, x, y, z;
    __device__ Dual(float v, float x=0, float y=0, float z=0): v(v), x(x), y(y), z(z) {}
};
__device__ inline Dual operator+(Dual a, Dual b) {
    return {a.v+b.v, a.x+b.x, a.y+b.y, a.z+b.z};
}
__device__ inline Dual operator-(Dual a, Dual b) {
    return {a.v-b.v, a.x-b.x, a.y-b.y, a.z-b.z};
}
__device__ inline Dual operator*(Dual a, Dual b) {
    return {a.v*b.v, a.x*b.v+a.v*b.x, a.y*b.v+a.v*b.y, a.z*b.v+a.v*b.z};
}

struct Channels {
    float *l1, *l2, *l4, *l6;
    template<int L, int M, class T>
    __device__ inline void visit(int i, T value, float3 &grad) const {
        if constexpr (L==1 || L==2 || L==4 || L==6) {
            float *out = L==1 ? l1 : L==2 ? l2 : L==4 ? l4 : l6;
            float &slot = out[size_t(i)*(2*L+1) + (L+M)];
            if constexpr (std::is_same_v<T,float>) {
                slot = value;
            } else {
                grad.x += slot*value.x;
                grad.y += slot*value.y;
                grad.z += slot*value.z;
            }
        }
    }
};

// For fixed m, advance l by the normalized associated Legendre recurrence.
// r^2 keeps this homogeneous even for vectors clamped during normalization.
template<int L, int M, class T>
__device__ __forceinline__ void degrees(int i, Channels out, T y, T r2,
                                        T re, T im, T prev, T cur, float3 &grad) {
    out.visit<L,M>(i, re*cur, grad);
    if constexpr (M>0) out.visit<L,-M>(i, im*cur, grad);
    if constexpr (L<6) {
        constexpr int j=L+1, d=j*j-M*M;
        const float a = sqrtf(float(4*j*j-1)/d);
        const float b = sqrtf(float((2*j+1)*(L*L-M*M))/((2*j-3)*d));
        T next = a*y*cur;
        if constexpr (L>M) next = next - b*r2*prev;
        degrees<L+1,M>(i,out,y,r2,re,im,cur,next,grad);
    }
}

template<int M, class T>
__device__ __forceinline__ void orders(int i, Channels out, T x, T y, T z,
                                       T r2, T re, T im, float3 &grad) {
    degrees<M,M>(i,out,y,r2,re,im,T(0),T(1),grad);
    if constexpr (M<6) {
        const float scale = M==0 ? sqrtf(3.f) : sqrtf(float(2*M+3)/(2*M+2));
        orders<M+1>(i,out,x,y,z,r2,scale*(z*re-x*im),scale*(x*re+z*im),grad);
    }
}

template<bool Backward>
__global__ void sh_kernel(int n, const float3 *vectors, Channels out, float3 *result) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i>=n) return;
    float3 v = vectors[i];
    float r = sqrtf(v.x*v.x + v.y*v.y + v.z*v.z);
    float inv = 1.f/fmaxf(r,1.e-12f);
    float x=v.x*inv, y=v.y*inv, z=v.z*inv;
    float3 grad{};
    constexpr float base=0.28209479177387814f;
    if constexpr (Backward) {
        Dual X(x,1,0,0), Y(y,0,1,0), Z(z,0,0,1);
        orders<0>(i,out,X,Y,Z,X*X+Y*Y+Z*Z,Dual(base),Dual(0),grad);
        float dot = r>=1.e-12f ? x*grad.x+y*grad.y+z*grad.z : 0.f;
        result[i] = make_float3((grad.x-x*dot)*inv, (grad.y-y*dot)*inv, (grad.z-z*dot)*inv);
    } else {
        orders<0>(i,out,x,y,z,x*x+y*y+z*z,base,0.f,grad);
    }
}

extern "C" int harmonics(cudaStream_t stream, int n, const float3 *vectors,
                         float *l1, float *l2, float *l4, float *l6, float3 *grad) {
    if (!n) return 0;
    Channels out{l1,l2,l4,l6};
    int blocks = (n-1)/128+1;
    if (grad) sh_kernel<true><<<blocks,128,0,stream>>>(n,vectors,out,grad);
    else sh_kernel<false><<<blocks,128,0,stream>>>(n,vectors,out,nullptr);
    return cudaGetLastError();
}
