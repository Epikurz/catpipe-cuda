#include <cuda_runtime.h>
#include <curand_kernel.h>

// One block per independent trajectory. All coordinates stay unwrapped.
using V = double3;
__device__ V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
__device__ V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
__device__ V operator*(double k,V a){return {k*a.x,k*a.y,k*a.z};}
__device__ double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ double sum(double x){
    __shared__ double partial[32];
    const int lane=threadIdx.x%32;
    for(int s=16;s;s/=2) x+=__shfl_down_sync(0xffffffff,x,s);
    __syncthreads();
    if(!lane) partial[threadIdx.x/32]=x;
    __syncthreads();
    x=lane<blockDim.x/32 ? partial[lane] : 0.;
    for(int s=16;s;s/=2) x+=__shfl_down_sync(0xffffffff,x,s);
    return __shfl_sync(0xffffffff,x,0);
}
__device__ V total(V v){return {sum(v.x),sum(v.y),sum(v.z)};}

__global__ void __launch_bounds__(1024) propagate(
    int n,int count,int stride,int mode,unsigned long long seed,
    double dt,double decay,double kt,int *status,int *steps,const double4 *params,
    const V *normal,const double *path,V *xyz,V *vel,float3 *model,
    const double *energy,const float3 *forces,V *rows,V *frames){
    const bool radial=mode==1, vertical=mode==2;
    const int t=threadIdx.x, r=blockIdx.x, i=r*n+t;
    __shared__ int j;
    if(!t) j=steps[r]++;
    __syncthreads();
    if(j>=count) return;
    const double4 p=t<n ? params[t] : double4{}; // a, b, inverse mass, thermal speed
    V x=t<n ? xyz[i] : V{}, v=t<n ? vel[i] : V{};
    float3 raw=t<n ? forces[i] : float3{};
    V f={raw.x,raw.y,raw.z};
    V d=total(p.x*x);
    V u=radial ? (1./sqrt(dot(d,d)))*d : *normal;
    double value=dot(d,u), q=path[j], load=sum(p.y*dot(f,u));
    if(!isfinite(dot(f,f)) || !isfinite(energy[r]) || !(fabs(value-q)<=1e-7))
        atomicExch(status+2,1);
    if(!t) rows[(size_t)r*count+j]={energy[r],-load-(radial ? 2.*kt/q : 0.),value-q};
    if(t<n && (j%stride==0 || j==count-1)){
        size_t nf=2+(count-2)/stride;
        frames[(r*nf+j/stride+(j%stride!=0))*n+t]=x;
    }
    if(j==count-1){
        if(!t) atomicAdd(status,1);
        return;
    }

    // BAOAB: consecutive half kicks share the same model evaluation.
    v=v+((j ? dt : .5*dt)*.00964853321566533*p.z)*f;
    v=v-p.y*(vertical ? total(p.x*v) : sum(p.x*dot(v,u))*u);
    for(int halfstep=0;halfstep<2;halfstep++){
        double next=halfstep ? path[j+1] : .5*(q+path[j+1]);
        if(radial){
            // Exact free angular drift at linearly changing radius. Preserve r*v_t.
            V w=total(p.x*v);
            double speed=sqrt(dot(w,w)), s,c;
            sincos(.5*dt*speed/next,&s,&c);
            V dir=c*u+(speed ? s/speed : 0.)*w;
            x=x+.5*dt*(v-p.y*w)+p.y*(next*dir-value*u);
            v=v+p.y*((value/next)*(c*w-(speed*s)*u)-w);
            u=dir;
        }else x=x+.5*dt*v+(p.y*(next-value))*u;
        value=next;
        if(!halfstep){
            curandStatePhilox4_32_10_t state;
            curand_init(seed,(unsigned long long)i,4ULL*j,&state);
            float4 g=curand_normal4(&state);
            v=decay*v+(sqrt(1.-decay*decay)*p.w)*V{g.x,g.y,g.z};
            v=v-p.y*(vertical ? total(p.x*v) : sum(p.x*dot(v,u))*u);
        }
    }
    if(t<n){
        xyz[i]=x;
        vel[i]=v;
        model[i]={float(x.x),float(x.y),float(x.z)};
    }
}

extern "C" int growth_step(cudaStream_t stream,int replicas,int n,int count,
    int stride,int radial,unsigned long long seed,double dt,double decay,double kt,
    int *status,int *steps,const double4 *params,const V *normal,const double *path,
    V *xyz,V *vel,float3 *model,const double *energy,const float3 *forces,V *rows,V *frames){
    propagate<<<replicas,32*((n+31)/32),0,stream>>>(n,count,stride,radial,seed,dt,
        decay,kt,status,steps,params,normal,path,xyz,vel,model,energy,forces,rows,frames);
    return cudaGetLastError();
}
