// Group by signed m to feed GEMMs directly.
#include "s2_fused.cu"
#include <cuda_fp16.h>

namespace {
constexpr int R = (K+L+1)/2; // independent radial channels
constexpr int Z = (L+1)*64+576;
__device__ constexpr int group(int i) {
    return i<L+1 ? 0 : i<3*L+1 ? L+1 : i<5*L-1 ? 3*L+1 : 5*L-1;
}
__device__ constexpr int magnitude(int i) {
    return i<L+1 ? 0 : i<3*L+1 ? 1 : i<5*L-1 ? 2 : 3;
}
__device__ constexpr int degree(int i) {
    int m=magnitude(i);
    return m+(i-group(i))%(L+1-m);
}
__device__ constexpr int harmonic(int i) {
    int l=degree(i), m=magnitude(i);
    return l*(l+1)+(i-group(i)<L+1-m ? m : -m);
}
__device__ constexpr int radial(int i) {
    int m=magnitude(i);
    return m*(L+1)-m*(m-1)/2+degree(i)-m;
}
__device__ constexpr int span(int i) {
    return i<L+1 ? L+1 : 2*(L+1-magnitude(i));
}
__device__ constexpr int reduced(int i) {
    int d=degree(i)-A;
    return harmonic(i)-(d>0 ? d*d : 0);
}
template<int C>
__device__ __forceinline__ float read_group(const float *a0,const float *a1,
        const float *a2,const float *a3,int i,int e,int c) {
    if (i<L+1) return a0[e*(C==64 ? Z : (L+1)*128)+(C==64 ? 576 : 0)+i*C+c];
    const float *p=magnitude(i)==1 ? a1 : magnitude(i)==2 ? a2 : a3;
    return p[(e*span(i)+i-group(i))*C+c];
}
__device__ __forceinline__ int offset(int i,int e,int edges,int c) {
    return (edges*group(i)+e*span(i)+i-group(i))*c;
}

template<class T>
__global__ void gather_rotate(const float *x,const long long *src,const long long *dst,
                              const float *w,const float *rad,T *out,int edges) {
    int e=blockIdx.x, c=threadIdx.x;
    int node=c<128 ? src[e] : dst[e];
    x += node*(H*128) + c%128;
    w += e*(H*H);
    float v[H];
    #pragma unroll
    for (int j=0;j<H;++j) v[j]=x[j*128];
    #pragma unroll
    for (int i=0;i<K;++i) {
        int l=degree(i);
        float y=0;
        #pragma unroll
        for (int j=0;j<2*L+1;++j)
            if(j<=2*l) y+=v[l*l+j]*w[harmonic(i)*H+l*l+j];
        out[offset(i,e,edges,256)+c]=y*rad[(e*R+radial(i))*256+c];
    }
}

// Keep both SO(2) convolutions in m order through the spherical activation.
template<class T>
__global__ void packed_s2(const float *a0,const float *a1,const float *a2,const float *a3,
                          const float *weights,T *out,int edges) {
    __shared__ float w[2*W];
    for(int i=threadIdx.x;i<2*W;i+=blockDim.x) w[i]=weights[i];
    __syncthreads();
    int e=blockIdx.x*2+threadIdx.x/64,c=threadIdx.x%64;
    if(e>=edges) return;
    float input[K], sum[K]={};
    #pragma unroll
    for(int i=0;i<K;++i) {
        input[reduced(i)]=read_group<64>(a0,a1,a2,a3,i,e,c);
    }
    activate(w,input,sum);
    out[e*(L+1)*64+c]=silu(a0[e*Z+512+c]);
    #pragma unroll
    for(int i=1;i<K;++i) {
        out[offset(i,e,edges,64)+c]=sum[reduced(i)];
    }
}

__global__ void reduce_rotate(const float *a0,const float *a1,const float *a2,const float *a3,
                              const float *alpha,const float *w,const long long *dst,
                              float *nodes) {
    int e=blockIdx.x,c=threadIdx.x;
    nodes += dst[e]*(H*128)+c;
    float weight=alpha[e*8+c/16], v[K];
    w+=e*(H*H);
    #pragma unroll
    for(int i=0;i<K;++i)
        v[i]=weight*read_group<128>(a0,a1,a2,a3,i,e,c);
    #pragma unroll
    for(int j=0;j<H;++j) {
        int l=j<1 ? 0 : j<4 ? 1 : j<9 ? 2 : j<16 ? 3 : j<25 ? 4 : j<36 ? 5 : 6;
        float scale=l>A ? sqrtf(float(2*l+1)/M) : 1.f;
        float y=0;
        #pragma unroll
        for(int i=0;i<K;++i)
            if(degree(i)==l) y+=v[i]*(w[harmonic(i)*H+j]*scale);
        atomicAdd(nodes+j*128,y);
    }
}
}
extern "C" int eq_in(const float*x,const long long*src,const long long*dst,const float*w,
                     const float*r,float*out,int e,cudaStream_t s) {
    gather_rotate<<<e,256,0,s>>>(x,src,dst,w,r,out,e);
    return cudaGetLastError();
}
extern "C" int eq_act(const float*a,const float*b,const float*c,const float*d,const float*w,
                      float*out,int e,cudaStream_t s) {
    packed_s2<<<(e+1)/2,128,0,s>>>(a,b,c,d,w,out,e);
    return cudaGetLastError();
}
extern "C" int eq_out(const float*a,const float*b,const float*c,const float*d,const float*alpha,
                      const float*w,const long long*dst,float*out,int e,cudaStream_t s) {
    reduce_rotate<<<e,128,0,s>>>(a,b,c,d,alpha,w,dst,out);
    return cudaGetLastError();
}
extern "C" int eq_in16(const float*x,const long long*src,const long long*dst,const float*w,
                     const float*r,__half*out,int e,cudaStream_t s) {
    gather_rotate<<<e,256,0,s>>>(x,src,dst,w,r,out,e);
    return cudaGetLastError();
}
extern "C" int eq_act16(const float*a,const float*b,const float*c,const float*d,const float*w,
                      __half*out,int e,cudaStream_t s) {
    packed_s2<<<(e+1)/2,128,0,s>>>(a,b,c,d,w,out,e);
    return cudaGetLastError();
}
