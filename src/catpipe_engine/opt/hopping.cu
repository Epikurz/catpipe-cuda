// One block per walker. Positions and MD velocities are in Angstrom and fs.
// Quench uses fictitious unit masses. Rejected moves never reach the predictor.
#include <cuda_runtime.h>
using V = double3;
__device__ V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
__device__ V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
__device__ V operator*(double k,V a){return {k*a.x,k*a.y,k*a.z};}
__device__ double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ V mic(V d,const V *box,int images){
    // Reduced basis, periodic reciprocal vectors, then allowed neighbor shifts.
    V q=d;
    for(int j=0;j<3;++j) q=q-nearbyint(dot(d,box[3+j]))*box[j];
    V best=q;
    for(int j=0;j<images;++j){
        V v=q+box[6+j];
        if(dot(v,v)<dot(best,best)) best=v;
    }
    return best;
}
struct State {
    int phase,md,relax,minima,falling,positive,collisions,backtracks;
    double last,step,alpha,energy,fmax;
};
__global__ void advance(int n,int pairs,int images,int skip,int target,int mdmax,int optmax,
        double dt,double tolerance,int *status,State *states,const double *inv,
        const V *box,const double4 *limits,V *x,V *velocity,V *previous,
        float3 *model,const double *energies,const float3 *forces,double2 *ranges){
    int r=blockIdx.x,t=threadIdx.x,i=r*n+t;
    State &s=states[r];
    __shared__ int phase,bad,stop;
    __shared__ double step,alpha,ratio;
    __shared__ V trial[1024];
    V *speeds=velocity+r*blockDim.x;
    if(t==0){phase=s.phase;stop=0;}
    __syncthreads();
    if(phase>=2) return;
    V p=t<n ? x[i]:V{};
    V v=t<n ? speeds[t]:V{};
    double massinv=t<n ? inv[t]:0.;
    float3 raw=massinv>0 ? forces[i]:float3{};
    V f={raw.x,raw.y,raw.z};
    if(!isfinite(dot(f,f)) || !isfinite(energies[r])) atomicExch(status+2,1);
    // Record distances at all evaluated geometries, including initial and final.
    for(int j=t;j<pairs;j+=blockDim.x){
        double4 b=limits[j];
        V d=mic(x[r*n+int(b.x)]-x[r*n+int(b.y)],box,images);
        double q=dot(d,d);
        double2 &range=ranges[r*pairs+j];
        range.x=fmin(range.x,q); range.y=fmax(range.y,q);
        if(!(q>=b.z && q<=b.w)) atomicExch(status+2,1);
    }
    __syncthreads();
    if(!phase){
        // On the first rising sample, quench the preceding low point.
        if(!t){
            double e=energies[r];
            bool low=s.md>0 && s.falling && e>s.last;
            if(low && s.md-1>=skip) ++s.minima;
            if(s.minima>=target || s.md>=mdmax){
                s.phase=1;
                stop=low ? 2:1;
            }
            s.falling=(s.md>0 && e<s.last);
            s.last=e;
            step=s.md ? dt:.5*dt;
            if(!stop) ++s.md;
        }
        __syncthreads();
        if(stop){
            if(t<n){
                if(stop==2) p=previous[i];
                speeds[t]={}; x[i]=p;
                model[i]={float(p.x),float(p.y),float(p.z)};
            }
            return;
        }
        if(t<n) previous[i]=p;
        v=v+(step*.00964853321566533*massinv)*f;
        speeds[t]=v;
        trial[t]=p+dt*v;
    }else{
        // Reuse trial as reduction scratch before proposing a FIRE step.
        trial[t]={dot(v,f),dot(v,v),dot(f,f)};
        speeds[t].x=dot(f,f);
        __syncthreads();
        for(int stride=blockDim.x/2;stride;stride/=2){
            if(t<stride){
                trial[t]=trial[t]+trial[t+stride];
                speeds[t].x=fmax(speeds[t].x,speeds[t+stride].x);
            }
            __syncthreads();
        }
        if(!t){
            s.energy=energies[r]; s.fmax=sqrt(speeds[0].x);
            if(s.fmax<=tolerance || s.relax>=optmax){
                s.phase=s.fmax<=tolerance ? 2:3;
                atomicAdd(status,1); stop=1;
            }else{
                V z=trial[0];
                if(z.x>0){
                    if(++s.positive>5){s.step=fmin(.13,s.step*1.1);s.alpha*=.99;}
                    alpha=s.alpha; ratio=sqrt(z.y/z.z);
                }else{
                    s.positive=0; s.alpha=.1;
                    if(s.relax) s.step=fmax(1.e-5,s.step*.5);
                    alpha=1.; ratio=0.;
                }
                step=s.step; ++s.relax;
            }
        }
        __syncthreads();
        if(stop) return;
        v=(1.-alpha)*v+(alpha*ratio+step)*f;
        V dx=step*v;
        speeds[t]=v;
        trial[t]=p+fmin(1.,.08/sqrt(fmax(1.e-30,dot(dx,dx))))*dx;
    }
    __syncthreads();
    // Resolve one conflicting pair at a time, rechecking all shared bonds.
    // MD reflects normal relative momentum; FIRE backtracks the entire step.
    for(int attempt=0;attempt<=12;++attempt){
        if(!t) bad=pairs;
        __syncthreads();
        for(int j=t;j<pairs;j+=blockDim.x){
            double4 b=limits[j];
            V d=mic(trial[int(b.x)]-trial[int(b.y)],box,images);
            if(!(dot(d,d)>=b.z && dot(d,d)<=b.w)) atomicMin(&bad,j);
        }
        __syncthreads();
        int conflict=bad;
        __syncthreads();
        if(conflict==pairs) break;
        if(attempt==12){
            if(!phase){
                trial[t]=p; speeds[t]=(-1.)*v;
            }else{
                if(!t){s.phase=4;atomicAdd(status,1);}
                return;
            }
            break;
        }
        if(!phase){
            if(!t){
                ++s.collisions;
                double4 b=limits[conflict];
                int a=int(b.x),c=int(b.y);
                V d=mic(x[r*n+a]-x[r*n+c],box,images);
                double h=2.*dot(d,speeds[a]-speeds[c])/(dot(d,d)*(inv[a]+inv[c]));
                speeds[a]=speeds[a]-(h*inv[a])*d;
                speeds[c]=speeds[c]+(h*inv[c])*d;
            }
            __syncthreads();
            trial[t]=p+dt*speeds[t];
        }else{
            if(!t) ++s.backtracks;
            trial[t]=.5*(p+trial[t]); speeds[t]={};
        }
        __syncthreads();
    }
    if(t<n){
        V q=trial[t];
        if(!isfinite(dot(q,q))) atomicExch(status+2,1);
        x[i]=q;
        model[i]={float(q.x),float(q.y),float(q.z)};
    }
}
extern "C" int hop_step(cudaStream_t stream,int walkers,int n,int pairs,int images,int skip,
        int target,int mdmax,int optmax,double dt,double tolerance,int *status,State *states,
        const double *inv,const V *box,const double4 *limits,V *x,V *velocity,V *previous,
        float3 *model,const double *energies,const float3 *forces,double2 *ranges){
    static_assert(sizeof(State)==72);
    int threads=32;
    while(threads<n) threads*=2;
    advance<<<walkers,threads,0,stream>>>(n,pairs,images,skip,target,mdmax,optmax,dt,tolerance,
        status,states,inv,box,limits,x,velocity,previous,model,energies,forces,ranges);
    return cudaGetLastError();
}
