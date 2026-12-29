#include <cuda_runtime.h>
#include <stdint.h>
#include "motion.cuh"

// One block per search. Padded threads take part in all reductions.
using V = double3;
__device__ V operator+(V a,V b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
__device__ V operator-(V a,V b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
__device__ V operator*(double s,V a) { return {s*a.x,s*a.y,s*a.z}; }
__device__ double dot(V a,V b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
__device__ V wide(float3 a) { return {a.x,a.y,a.z}; }
__device__ float3 narrow(V a) { return {float(a.x),float(a.y),float(a.z)}; }

template<bool peak=false>
__device__ double reduce(double v) {
    __shared__ double warp[32];
    int lane = threadIdx.x % 32;
    for (int k=16;k;k/=2) {
        double w = __shfl_down_sync(0xffffffff,v,k);
        v = peak ? fmax(v,w) : v+w;
    }
    __syncthreads();
    if (!lane) warp[threadIdx.x/32]=v;
    __syncthreads();
    v = lane < blockDim.x/32 ? warp[lane] : 0.;
    for (int k=16;k;k/=2) {
        double w = __shfl_down_sync(0xffffffff,v,k);
        v = peak ? fmax(v,w) : v+w;
    }
    return __shfl_sync(0xffffffff,v,0);
}

__device__ double inner(V a,V b) { return reduce(dot(a,b)); }
__device__ V unit(V a) { return (1./sqrt(inner(a,a)))*a; }

enum Phase { CENTER, ENDPOINT, TRIAL };
struct State {
    int phase, steps, calls, rotations, used, head;
    double energy, rotation_curvature, previous_curvature, projection, residual, dt, mix;
    int good;
};

// Each replay consumes exactly one geometry per live slot. The center remains
// in double precision between replays. Only model inputs/forces are float32.
__global__ void __launch_bounds__(1024) advance(int tasks, int n, int m, int limit, int rotmax, int method, int fast, double dt0, double dtmax, double damping,
                        double dr, double low, double high, double tol,
                        double maxstep, double alpha,
                        int64_t *ids, int *status, const V *initial, const V *modes,
                        const bool *fixed, float3 *pos, const double *energy,
                        const float3 *forces, State *states, V *work, double *scalars,
                        V *final_x, V *final_f, V *final_mode, double *history, int *completed) {
    int b=blockIdx.x, a=threadIdx.x, i=b*n+a;
    __shared__ int id, next;
    __shared__ State snapshot;
    if (!a) { id=ids[b]; snapshot=states[b]; }
    __syncthreads();
    if (id<0) return;
    State st=snapshot;
    ++st.calls;
    int j=id*n+a;
    bool real=a<n, mobile=real && !fixed[j];
    V raw=real ? wide(forces[i]) : V{};
    if (!isfinite(energy[b]) || !isfinite(dot(raw,raw))) atomicExch(status+2,1);
    V force=mobile ? raw : V{};

    // Slot-local vectors and circular L-BFGS history, never shared by slots.
    V *center=work+long(b)*(8+2*m)*n, *axis=center+n, *central=axis+n;
    V *previous=central+n, *search=previous+n, *tangent=search+n;
    V *old_x=tangent+n, *old_force=old_x+n, *s=old_force+n, *y=s+m*n;
    double *rho=scalars+long(b)*2*m, *coeff=rho+m;
    if (st.phase==CENTER) {
        if (real) {
            if (!st.steps) { center[a]=initial[j]; axis[a]=modes[j]; }
            central[a]=raw;
            pos[i]=narrow(center[a]+dr*axis[a]);
        }
        if (!a) {
            st.phase=ENDPOINT;
            st.energy=energy[b];
            st.rotations=0;
            states[b]=st;
        }
        return;
    }
    V x=real ? center[a] : V{}, u=real ? axis[a] : V{};
    V f=mobile ? central[a] : V{};
    V action=(1./dr)*(force-f);
    constexpr double invsqrt2=0.7071067811865475244;
    double peak=sqrt(reduce<true>(dot(f,f)));
    // Always resolve the final rotation directly for convergence and the step limit.
    bool coarse=fast && peak>2.*tol && st.steps<limit;
    bool interpolated=false;
    if (st.phase==TRIAL) {
        V v=real ? tangent[a] : V{};
        double slope=inner(action,invsqrt2*(v-u));
        double angle=.5*atan2(st.projection,-slope);
        double c=cos(angle), sn=sin(angle);
        // At the last rotation the translation only uses the sign of curvature.
        // Reconstruct -H u' from the actions along u and (u+v)/sqrt(2).
        // Require a small angle and robust negative curvature on both axes.
        V rotated=unit(c*u+sn*v);
        ++st.rotations;
        if (coarse && (st.rotations>=rotmax || st.residual<high)
            && st.rotation_curvature < -.5 && fabs(angle)<.35) {
            V old_action=(real ? previous[a] : V{})-st.rotation_curvature*u;
            V estimate=(c-sn)*old_action+(sn/invsqrt2)*action;
            if (-inner(estimate,rotated)<-.5) {
                action=estimate;
                interpolated=true;
            }
        }
        u=rotated;
        if (real) axis[a]=u;
        if (!interpolated) {
            if (real) pos[i]=narrow(x+dr*u);
            if (!a) {
                st.phase=ENDPOINT;
                states[b]=st;
            }
            return;
        }
    }

    double curvature=-inner(action,u);
    V t=action+curvature*u;
    double residual=sqrt(inner(t,t));
    double threshold=coarse && curvature<-.5 ? fmax(low,fmin(.3,high)) : low;
    if (st.rotations<rotmax && residual>threshold && (!st.rotations || st.residual>=high)) {
        V g=t;
        if (st.rotations) {
            V prev=real ? previous[a] : V{};
            double den=inner(prev,prev), overlap=inner(t,prev);
            if (den>0 && fabs(overlap)<=.5*den)
                g=g+(inner(t,t-prev)/den)*(real ? search[a] : V{});
        }
        g=g-inner(g,u)*u;
        if (inner(g,t)<=0) g=t;
        V v=unit(g);
        double projection=inner(t,v);
        if (real) {
            previous[a]=t; search[a]=g; tangent[a]=v;
            pos[i]=narrow(x+(dr*invsqrt2)*(u+v));
        }
        if (!a) {
            st.phase=TRIAL;
            st.rotation_curvature=curvature;
            st.projection=projection;
            st.residual=residual;
            states[b]=st;
        }
        return;
    }

    if (!isfinite(curvature) || !isfinite(residual)) atomicExch(status+2,2);
    double *row=history+(long(id)*(limit+1)+st.steps)*8;
    if (!a) {
        row[0]=st.energy; row[1]=peak; row[2]=curvature; row[3]=residual;
        row[4]=st.rotations; row[5]=st.calls; row[7]=interpolated;
    }
    int reason=peak<=tol && curvature<0 ? 1 : st.steps>=limit ? 2 : 0;
    V updated=x;
    if (!reason) {
        V parallel=inner(f,u)*u;
        V effective=curvature<0 ? f-2.*parallel : -1.*parallel;
        if (method!=LBFGS) {
            bool reset=!st.steps || (st.previous_curvature<0)!=(curvature<0);
            V v=mobile && !reset ? old_x[a] : V{};
            double power=inner(v,effective);
            double vv=inner(v,v);
            double ff=inner(effective,effective);
            Motion update=motion(method,reset,power,vv,ff,st.dt,dt0,dtmax,damping,st.mix,st.good);
            st.dt=update.dt; st.mix=update.mix; st.good=update.good;
            v=update.keep*v+update.gain*effective;
            double scale=maxstep/fmax(maxstep,st.dt*sqrt(reduce<true>(dot(v,v))));
            if (mobile) {
                updated=x+(st.dt*scale)*v;
                old_x[a]=method==DAMPED ? scale*v : v;
            }
        } else {
            if (st.steps && m) {
                V dx=real ? x-old_x[a] : V{};
                V dy=real ? old_force[a]-effective : V{};
                double sy=inner(dx,dy);
                if ((st.previous_curvature<0)!=(curvature<0) || sy<=1.e-14) {
                    st.used=0;
                } else {
                    int h=st.head;
                    if (real) { s[h*n+a]=dx; y[h*n+a]=dy; }
                    if (!a) rho[h]=1./sy;
                    st.used=min(m,st.used+1);
                    st.head=(h+1)%m;
                }
            }
            __syncthreads();
            V q=effective;
            for (int k=1;k<=st.used;++k) {
                int h=(st.head+m-k)%m;
                double c=rho[h]*inner(real ? s[h*n+a] : V{},q);
                if (!a) coeff[h]=c;
                if (real) q=q-c*y[h*n+a];
            }
            q=(1./alpha)*q;
            __syncthreads();
            for (int k=st.used;k>0;--k) {
                int h=(st.head+m-k)%m;
                double c=coeff[h]-rho[h]*inner(real ? y[h*n+a] : V{},q);
                if (real) q=q+c*s[h*n+a];
            }
            double scale=maxstep/fmax(maxstep,sqrt(reduce<true>(dot(q,q))));
            if (mobile) updated=x+scale*q;
            if (real) { old_x[a]=x; old_force[a]=effective; }
        }
        if (inner(updated-x,updated-x)==0) reason=3;
    }
    if (reason) {
        if (real) { final_x[j]=x; final_f[j]=central[a]; final_mode[j]=u; }
        if (!a) {
            row[6]=reason;
            completed[id]=st.steps;
            atomicAdd(status,1);
            next=atomicAdd(status+3,1);
            ids[b]=next<tasks ? next : -1;
            states[b]=State{};
        }
        __syncthreads();
        if (real) pos[i]=narrow(initial[(next<tasks ? next : 0)*n+a]);
    } else {
        if (real) { center[a]=updated; pos[i]=narrow(updated); }
        if (!a) {
            st.previous_curvature=curvature;
            st.phase=CENTER;
            ++st.steps;
            states[b]=st;
        }
    }
}

extern "C" int state_bytes() { return sizeof(State); }

extern "C" int dimer_step(cudaStream_t stream, int slots, int tasks, int n, int m,
                          int limit, int rotmax, int method, int fast, double dt0, double dtmax, double damping, double dr, double low, double high,
                          double tol, double maxstep, double alpha, int64_t *ids,
                          int *status, const V *initial, const V *modes, const bool *fixed,
                          float3 *pos, const double *energy, const float3 *forces,
                          State *states, V *work, double *scalars, V *final_x, V *final_f,
                          V *final_mode, double *history, int *completed) {
    advance<<<slots,((n+31)/32)*32,0,stream>>>(tasks,n,m,limit,rotmax,method,fast,dt0,dtmax,damping,dr,low,high,tol,
        maxstep,alpha,ids,status,initial,modes,fixed,pos,energy,forces,states,work,scalars,
        final_x,final_f,final_mode,history,completed);
    return cudaGetLastError();
}
