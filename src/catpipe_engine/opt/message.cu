// SphConv3 aggregation. Each atom has k neighbor slots and 128 feature channels.
#include <cuda_runtime.h>
#include <stdint.h>

template<int H>
__global__ void forward(int n, int k, const float *down, const float *radial,
                        const int64_t *edges, const float *a, const float *b,
                        float *scalar, float *low, float *high) {
    const int i=blockIdx.x/4, t=threadIdx.x, lane=t%32, ch=(blockIdx.x%4)*32+lane;
    constexpr int rows=4+H;
    __shared__ float partial[rows][128];
    float sum[rows]={};
    for(int j=t/32; j<k; j+=4) {
        size_t e=size_t(i)*k+j;
        int64_t src=edges[e];
        if (src < 0 || src >= n) continue;
        float p=down[src*128+ch]*radial[e*128+ch];
        sum[0]+=p;
        #pragma unroll
        for(int m=0;m<3;++m) sum[1+m]+=p*a[e*3+m];
        #pragma unroll
        for(int m=0;m<H;++m) sum[4+m]+=p*b[e*H+m];
    }
    #pragma unroll
    for(int m=0;m<rows;++m) partial[m][t]=sum[m];
    __syncthreads();
    for(int m=t/32;m<rows;m+=4) {
        float v=(partial[m][lane]+partial[m][lane+32])+
                (partial[m][lane+64]+partial[m][lane+96]);
        if(m==0) scalar[size_t(i)*128+ch]=v;
        else if(m<4) low[(size_t(i)*3+m-1)*128+ch]=v;
        else high[(size_t(i)*H+m-4)*128+ch]=v;
    }
}

// Eight warps share the output gradients of one center. A warp contracts
// four channels per lane and owns all derivatives for a single edge.
template<int H>
__global__ void backward(int n, int k, const float *down, const float *radial,
                         const int64_t *edges, const float *a, const float *b,
                         const float *scalar, const float *low, const float *high,
                         float *ddown, float *dr, float *da, float *db) {
    int chunks=(k+7)/8, i=blockIdx.x/chunks, t=threadIdx.x, lane=t%32;
    int j=(blockIdx.x%chunks)*8+t/32;
    constexpr int rows=4+H;
    __shared__ float g[rows][128];
    for(int m=t/128;m<rows;m+=2) {
        int c=t%128;
        g[m][c]=m==0 ? scalar[size_t(i)*128+c] :
                m<4 ? low[(size_t(i)*3+m-1)*128+c] : high[(size_t(i)*H+m-4)*128+c];
    }
    __syncthreads();
    if(j>=k) return;
    size_t e=size_t(i)*k+j;
    int64_t src=edges[e];
    if(src<0 || src>=n) {
        #pragma unroll
        for(int u=0;u<4;++u) dr[e*128+lane+32*u]=0;
        if(lane<3) da[e*3+lane]=0;
        if(lane<H) db[e*H+lane]=0;
        return;
    }
    float x[4],r[4],p[4],dp[4];
    #pragma unroll
    for(int u=0;u<4;++u) {
        int c=lane+32*u;
        x[u]=down[src*128+c];
        r[u]=radial[e*128+c];
        p[u]=x[u]*r[u];
        dp[u]=g[0][c];
    }
    #pragma unroll
    for(int m=1;m<rows;++m) {
        float y=m<4 ? a[e*3+m-1] : b[e*H+m-4];
        float dy=0;
        #pragma unroll
        for(int u=0;u<4;++u) {
            float v=g[m][lane+32*u];
            dp[u]+=v*y;
            dy+=p[u]*v;
        }
        #pragma unroll
        for(int step=16;step;step/=2) dy+=__shfl_down_sync(0xffffffff,dy,step);
        if(!lane) {
            if(m<4) da[e*3+m-1]=dy;
            else db[e*H+m-4]=dy;
        }
    }
    #pragma unroll
    for(int u=0;u<4;++u) {
        int c=lane+32*u;
        dr[e*128+c]=dp[u]*x[u];
        if(ddown) atomicAdd(ddown+src*128+c,dp[u]*r[u]);
    }
}

template<int H>
void launch(cudaStream_t stream,int n,int k,const float *down,const float *r,const int64_t *edges,
            const float *a,const float *b,float *z,float *lo,float *hi,
            float *dx,float *dr,float *da,float *db) {
    if(dr) backward<H><<<n*((k+7)/8),256,0,stream>>>(n,k,down,r,edges,a,b,z,lo,hi,dx,dr,da,db);
    else forward<H><<<4*n,128,0,stream>>>(n,k,down,r,edges,a,b,z,lo,hi);
}

extern "C" int message(cudaStream_t stream,int n,int k,int h,const float *down,const float *r,
                       const int64_t *edges,const float *a,const float *b,float *z,float *lo,
                       float *hi,float *dx,float *dr,float *da,float *db) {
    auto fn=h==5 ? launch<5> : h==9 ? launch<9> : launch<13>;
    fn(stream,n,k,down,r,edges,a,b,z,lo,hi,dx,dr,da,db);
    return cudaGetLastError();
}
