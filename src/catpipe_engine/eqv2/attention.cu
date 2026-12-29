// OC20 31M, L=4 and |m|<=2. Group by signed m to feed GEMMs directly.
#include "s2_fused.cu"
#include <cuda_fp16.h>

namespace {
__device__ constexpr int degree(int i) {
    return i < 5 ? i : i < 13 ? 1+(i-5)%4 : 2+(i-13)%3;
}
__device__ constexpr int harmonic(int i) {
    int l = degree(i);
    return l*(l+1)+(i<5 ? 0 : i<9 ? 1 : i<13 ? -1 : i<16 ? 2 : -2);
}
__device__ constexpr int radial(int i) {
    return i<5 ? i : i<13 ? 5+(i-5)%4 : 9+(i-13)%3;
}
__device__ constexpr int group(int i) {
    return i<5 ? 0 : i<13 ? 5 : 13;
}
__device__ constexpr int span(int i) {
    return i<5 ? 5 : i<13 ? 8 : 6;
}
// Outputs three matrices in a single allocation: [E,5*C], [E,8*C], [E,6*C].
__device__ __forceinline__ int offset(int i,int e,int edges,int c) {
    return (edges*group(i)+e*span(i)+i-group(i))*c;
}

template<class T>
__global__ void gather_rotate(const float *x,const long long *src,const long long *dst,
                              const float *w,const float *rad,T *out,int edges) {
    int e=blockIdx.x, c=threadIdx.x;
    int node=c<128 ? src[e] : dst[e];
    x += node*3200 + c%128;
    w += e*625;
    float v[25];
    #pragma unroll
    for (int j=0;j<25;++j) v[j]=x[j*128];
    #pragma unroll
    for (int i=0;i<19;++i) {
        int l=degree(i);
        float y=0;
        #pragma unroll
        for (int j=0;j<9;++j)
            if(j<=2*l) y+=v[l*l+j]*w[harmonic(i)*25+l*l+j];
        out[offset(i,e,edges,256)+c]=y*rad[(e*12+radial(i))*256+c];
    }
}

// Keep both SO(2) convolutions in m order through the spherical activation.
template<class T>
__global__ void packed_s2(const float *a0,const float *a1,const float *a2,
                          const float *weights,T *out,int edges) {
    __shared__ float w[2*W];
    for(int i=threadIdx.x;i<2*W;i+=blockDim.x) w[i]=weights[i];
    __syncthreads();
    int e=blockIdx.x*2+threadIdx.x/64,c=threadIdx.x%64;
    if(e>=edges) return;
    float input[K], sum[K]={};
    #pragma unroll
    for(int i=0;i<K;++i) {
        int j=harmonic(i)-(degree(i)==3 ? 1 : degree(i)==4 ? 4 : 0);
        input[j]= i<5 ? a0[e*896+576+i*64+c] :
                  i<13 ? a1[e*512+(i-5)*64+c] : a2[e*384+(i-13)*64+c];
    }
    activate(w,input,sum);
    out[e*320+c]=silu(a0[e*896+512+c]);
    #pragma unroll
    for(int i=1;i<K;++i) {
        int j=harmonic(i)-(degree(i)==3 ? 1 : degree(i)==4 ? 4 : 0);
        out[offset(i,e,edges,64)+c]=sum[j];
    }
}

__global__ void reduce_rotate(const float *a0,const float *a1,const float *a2,
                              const float *alpha,const float *w,const long long *dst,
                              float *nodes) {
    int e=blockIdx.x,c=threadIdx.x;
    nodes += dst[e]*3200+c;
    float weight=alpha[e*8+c/16], v[K];
    w+=e*625;
    #pragma unroll
    for(int i=0;i<K;++i)
        v[i]=weight*(i<5 ? a0[e*640+i*128+c] :
                     i<13 ? a1[e*1024+(i-5)*128+c] : a2[e*768+(i-13)*128+c]);
    #pragma unroll
    for(int j=0;j<25;++j) {
        int l=j<1 ? 0 : j<4 ? 1 : j<9 ? 2 : j<16 ? 3 : 4;
        float scale=l==3 ? 1.1832159566f : l==4 ? 1.3416407865f : 1.f;
        float y=0;
        #pragma unroll
        for(int i=0;i<K;++i)
            if(degree(i)==l) y+=v[i]*(w[harmonic(i)*25+j]*scale);
        atomicAdd(nodes+j*128,y);
    }
}
}
extern "C" int eq_in(const float*x,const long long*src,const long long*dst,const float*w,
                     const float*r,float*out,int e,cudaStream_t s) {
    gather_rotate<<<e,256,0,s>>>(x,src,dst,w,r,out,e);
    return cudaGetLastError();
}
extern "C" int eq_act(const float*a,const float*b,const float*c,const float*w,
                      float*out,int e,cudaStream_t s) {
    packed_s2<<<(e+1)/2,128,0,s>>>(a,b,c,w,out,e);
    return cudaGetLastError();
}
extern "C" int eq_out(const float*a,const float*b,const float*c,const float*alpha,
                      const float*w,const long long*dst,float*out,int e,cudaStream_t s) {
    reduce_rotate<<<e,128,0,s>>>(a,b,c,alpha,w,dst,out);
    return cudaGetLastError();
}
extern "C" int eq_in16(const float*x,const long long*src,const long long*dst,const float*w,
                     const float*r,__half*out,int e,cudaStream_t s) {
    gather_rotate<<<e,256,0,s>>>(x,src,dst,w,r,out,e);
    return cudaGetLastError();
}
extern "C" int eq_act16(const float*a,const float*b,const float*c,const float*w,
                      __half*out,int e,cudaStream_t s) {
    packed_s2<<<(e+1)/2,128,0,s>>>(a,b,c,w,out,e);
    return cudaGetLastError();
}
