#include <cuda_runtime.h>
#include "motion.cuh"

// One block per image for projection, one block for the coupled FIRE update.
constexpr int threads = 256;
template<bool peak=false>
__device__ double reduce(double x) {
    __shared__ double warp[8];
    int lane=threadIdx.x%32;
    for (int k=16;k;k/=2) {
        double y=__shfl_down_sync(0xffffffff,x,k);
        x=peak ? fmax(x,y) : x+y;
    }
    __syncthreads();
    if (!lane) warp[threadIdx.x/32]=x;
    __syncthreads();
    x=lane<8 ? warp[lane] : 0.;
    for (int k=16;k;k/=2) {
        double y=__shfl_down_sync(0xffffffff,x,k);
        x=peak ? fmax(x,y) : x+y;
    }
    return __shfl_sync(0xffffffff,x,0);
}

__global__ void project(int m,int n,double spring,const double *x,const bool *fixed,
                        const double *energy,const float *force,double *tangent,
                        double *effective,int *status) {
    const size_t b = blockIdx.y, offset = b*m*n*3;
    x += b*(m+2)*n*3; fixed += b*n; energy += b*(m+2);
    force += offset; tangent += offset; effective += offset; status += b*5;
    if (status[0]) return;
    int i=blockIdx.x+1, d=3*n;
    double back=energy[i-1]-energy[i], front=energy[i+1]-energy[i];
    double hi=fmax(fabs(back),fabs(front)), lo=fmin(fabs(back),fabs(front));
    double left=back>front ? hi : lo, right=back>front ? lo : hi;
    if ((back>0)!=(front>0)) {
        left=back>0; right=front>0;
    } else if (hi==0.) {
        left=right=1.;
    }
    double l=0., r=0., norm=0., dot=0.;
    for (int k=threadIdx.x;k<d;k+=threads) {
        int j=i*d+k, p=j-d;
        double a=x[j]-x[j-d], b=x[j+d]-x[j];
        if (fixed[k/3]) a=b=0.;
        double t=left*a+right*b;
        tangent[p]=t;
        l+=a*a; r+=b*b; norm+=t*t; dot+=t*force[p];
        if (!isfinite(force[p])) atomicExch(status+2,1);
    }
    l=sqrt(reduce(l)); r=sqrt(reduce(r)); norm=sqrt(reduce(norm));
    dot=reduce(dot)/norm;
    if (!(l>1.e-10 && r>1.e-10 && norm>0.) || !isfinite(dot) ||
        !isfinite(back) || !isfinite(front)) {
        atomicExch(status+2,1);
        return;
    }
    for (int k=threadIdx.x;k<d;k+=threads) {
        int p=(i-1)*d+k;
        double t=tangent[p]/norm;
        tangent[p]=t;
        effective[p]=fixed[k/3] ? 0. : force[p]+(spring*(r-l)-dot)*t;
    }
}

__device__ double max_atom(const double *vec,int count) {
    double peak=0.;
    for (int j=threadIdx.x;j<count;j+=threads) {
        const double *v=vec+3*j;
        peak=fmax(peak,v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
    }
    return sqrt(reduce<true>(peak));
}

// state = {dt, mixing, consecutive positive steps, previous climbing index}.
// status[3] counts accepted translations. Index zero means no climbing image.
__global__ void advance(int m,int n,int limit,int delay,int method,double damping,
                        double tol,double dt0,double dtmax,
                     double maxstep,int refine_every,double spacing,double *x,const double *energy,const float *force,
                     const double *tangent,double *effective,double *velocity,double *state,
                     double *history,int *status) {
    const size_t b = blockIdx.y, offset = b*m*n*3;
    x += b*(m+2)*n*3; energy += b*(m+2); force += offset;
    tangent += offset; effective += offset; velocity += offset;
    state += b*4; history += b*(limit+1)*4; status += b*5;
    if (status[0] || status[1] || status[2]) return;
    int step=status[3], count=m*n, d=3*n;
    int top=0;
    for (int i=1;i<=m+1;++i) if (energy[i]>energy[top]) top=i;
    double peak=max_atom(effective,count);
    int ci=delay>=0 && (step>=delay || peak<=tol || state[3]>0) && top>0 && top<=m ? top : 0;
    if (ci) {
        int start=(ci-1)*d;
        double dot=0.;
        for (int k=threadIdx.x;k<d;k+=threads) dot+=force[start+k]*tangent[start+k];
        dot=reduce(dot);
        // Remove spring and reverse the force parallel to the band.
        for (int k=threadIdx.x;k<d;k+=threads) {
            int j=start+k;
            if (tangent[j]!=0.) effective[j]=force[j]-2.*dot*tangent[j];
        }
        __syncthreads();
        peak=max_atom(effective,count);
    }
    double dt=state[0], mix=state[1];
    int good=int(state[2]);
    bool restart=ci!=int(state[3]);
    __syncthreads();
    if (!threadIdx.x) {
        double *row=history+4*step;
        row[0]=peak; row[1]=top; row[2]=ci; row[3]=energy[top];
    }
    // A resize ends this capture at a fully evaluated band. Keep the same
    // graph and optimizer state across checkpoints when spacing is adequate.
    if (refine_every && step<limit &&
        ((step && step%refine_every==0) || peak<=tol)) {
        double gap=0.;
        for (int j=threadIdx.x;j<count+n;j+=threads) {
            const double *a=x+3*j;
            const double dx=a[d]-a[0], dy=a[d+1]-a[1], dz=a[d+2]-a[2];
            gap=fmax(gap,dx*dx+dy*dy+dz*dz);
        }
        if (reduce<true>(gap)>spacing*spacing) {
            if (!threadIdx.x) { status[4]=1; status[0]=1; }
            return;
        }
    }
    if (peak<=tol || step>=limit) {
        if (!threadIdx.x) status[0]=1;
        return;
    }
    double power=0., vv=0., ff=0.;
    for (int j=threadIdx.x;j<3*count;j+=threads) {
        double v=velocity[j], f=effective[j];
        power+=v*f; vv+=v*v; ff+=f*f;
    }
    power=reduce(power); vv=reduce(vv); ff=reduce(ff);
    Motion update=motion(method,restart || !step,power,vv,ff,dt,dt0,dtmax,damping,mix,good);
    dt=update.dt; mix=update.mix; good=update.good;
    for (int j=threadIdx.x;j<3*count;j+=threads)
        velocity[j]=update.keep*velocity[j]+update.gain*effective[j];
    __syncthreads();
    double length=max_atom(velocity,count);
    double factor=maxstep/fmax(maxstep,dt*length);
    for (int j=threadIdx.x;j<3*count;j+=threads) {
        if (method==DAMPED) velocity[j]*=factor;
        x[d+j]+=dt*(method==DAMPED ? 1. : factor)*velocity[j];
    }
    if (!threadIdx.x) {
        state[0]=dt; state[1]=mix; state[2]=good; state[3]=ci;
        status[3]=step+1;
    }
}

// The driver polls one header. Each path owns five independent state words.
// build_edges writes neighbor overflow directly to the shared header.
__global__ void band_summary(int paths, int *header) {
    if (threadIdx.x) return;
    int done=0, invalid=0;
    for (int i=1;i<=paths;++i) {
        done+=header[5*i];
        invalid|=header[5*i+2];
    }
    header[0]=done;
    header[2]|=invalid;
}

extern "C" int neb_step(cudaStream_t stream,int paths,int m,int n,int limit,int delay,int method,double damping,double spring,
                        double tol,double dt,double dtmax,double maxstep,int refine_every,double spacing,double *x,
                        const bool *fixed,const double *energy,const float *force,
                        double *tangent,double *effective,double *velocity,double *state,
                        double *history,int *status) {
    int *header=status;
    if (paths>1) status+=5;
    project<<<dim3(m,paths),threads,0,stream>>>(m,n,spring,x,fixed,energy,force,tangent,effective,status);
    advance<<<dim3(1,paths),threads,0,stream>>>(m,n,limit,delay,method,damping,tol,dt,dtmax,maxstep,refine_every,spacing,x,energy,force,
                                  tangent,effective,velocity,state,history,status);
    if (paths>1) band_summary<<<1,1,0,stream>>>(paths,header);
    return cudaGetLastError();
}

// IDPP energy is sum_{i<j} (r_ij - target_ij)^2 / r_ij^4.
// Each lane evaluates pairs for one atom, with no per-image pair matrix.
// The 3x3 periodic dual projects onto a reduced lattice. Neighbor offsets
// cover the adjacent reduced cells for a skew box.
__global__ void idpp(int n,int m,int offsets,const double3 *x,const double2 *targets,
                     const double3 *geometry,double *energy,float3 *forces,int *status) {
    int b=blockIdx.x;
    const double3 *p=x+(b+1)*n;
    double fraction=double(b+1)/(m+1), e=0.;
    for (int i=threadIdx.x;i<n;i+=threads) {
        double3 f={};
        for (int j=0;j<n;++j) {
            if (i==j) continue;
            double3 d={p[j].x-p[i].x,p[j].y-p[i].y,p[j].z-p[i].z};
            double3 r=d;
            for (int k=0;k<3;++k) {
                double3 v=geometry[k], u=geometry[3+k];
                double shift=nearbyint(d.x*u.x+d.y*u.y+d.z*u.z);
                r.x-=shift*v.x; r.y-=shift*v.y; r.z-=shift*v.z;
            }
            double rr=r.x*r.x+r.y*r.y+r.z*r.z;
            d=r;
            for (int k=0;k<offsets;++k) {
                double3 s=geometry[6+k], t={r.x+s.x,r.y+s.y,r.z+s.z};
                double norm=t.x*t.x+t.y*t.y+t.z*t.z;
                if (norm<rr) { rr=norm; d=t; }
            }
            if (!(rr>1.e-18)) { atomicExch(status+2,1); continue; }
            double2 ends=targets[i*n+j];
            double dist=sqrt(rr), delta=dist-(ends.x+fraction*(ends.y-ends.x));
            double factor=2.*delta*(1.-2.*delta/dist)/(dist*rr*rr);
            e+=.5*delta*delta/(rr*rr);
            f.x+=factor*d.x; f.y+=factor*d.y; f.z+=factor*d.z;
        }
        forces[b*n+i]=make_float3(f.x,f.y,f.z);
    }
    e=reduce(e);
    if (!threadIdx.x) energy[b+1]=e;
}

extern "C" int idpp_force(cudaStream_t stream,int n,int m,int offsets,const double3 *x,
                          const double2 *targets,const double3 *geometry,double *energy,
                          float3 *forces,int *status) {
    idpp<<<m,threads,0,stream>>>(n,m,offsets,x,targets,geometry,energy,forces,status);
    return cudaGetLastError();
}
