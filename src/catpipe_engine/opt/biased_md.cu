#include <cuda_runtime.h>
#include <curand_kernel.h>

// Velocities live just before the final B kick. When biases change,
// the old and new potentials each contribute a half kick.
__global__ void advance(int size, int n, unsigned long long seed, double dt,
                        double decay, double kt, const long long *step,
                        const double *inverse_mass, const double3 *force,
                        const double3 *bias, const double3 *next_bias,
                        double3 *x, double3 *v, float3 *model, int *status) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=size) return;
    double inv = inverse_mass[i%n];
    double3 a=force[i], b=bias[i], c=next_bias[i], r=x[i], u=v[i];
    if (!isfinite(a.x+a.y+a.z+b.x+b.y+b.z+c.x+c.y+c.z)) {
        atomicExch(status+2,1);
        return;
    }
    if(inv==0.) return;
    curandStatePhilox4_32_10_t rng;
    curand_init(seed,i,4ULL*(*step),&rng);
    float4 g=curand_normal4(&rng);
    double scale=.00964853321566533*inv;
    double kick=.5*dt*scale, noise=sqrt(kt*scale*(1.-decay*decay));
    double prev=*step ? 1. : 0.;
    #pragma unroll
    for(int k=0;k<3;k++){
        double f=k==0?a.x:k==1?a.y:a.z;
        double old=k==0?b.x:k==1?b.y:b.z;
        double now=k==0?c.x:k==1?c.y:c.z;
        double vel=k==0?u.x:k==1?u.y:u.z;
        double gauss=k==0?g.x:k==1?g.y:g.z;
        vel+=kick*(prev*(f+old)+f+now);
        double after=decay*vel+noise*gauss;
        double dr=.5*dt*(vel+after);
        if(k==0){r.x+=dr;u.x=after;}
        if(k==1){r.y+=dr;u.y=after;}
        if(k==2){r.z+=dr;u.z=after;}
    }
    x[i]=r;
    v[i]=u;
    model[i]={float(r.x),float(r.y),float(r.z)};
}

extern "C" int biased_step(cudaStream_t stream,int walkers,int n,unsigned long long seed,
        double dt,double decay,double kt,const long long *step,const double *inverse_mass,
        const double3 *force,const double3 *bias,const double3 *next_bias,
        double3 *x,double3 *v,float3 *model,int *status){
    int size=walkers*n;
    advance<<<(size+127)/128,128,0,stream>>>(size,n,seed,dt,decay,kt,step,inverse_mass,
        force,bias,next_bias,x,v,model,status);
    return cudaGetLastError();
}
