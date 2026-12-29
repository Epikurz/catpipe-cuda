#include <cuda_runtime.h>
#include <stdint.h>

// A warp enumerates every image and atom in one frame in image-major order.
// LBFGS keeps a separate overflow counter per slot after the driver header.
__global__ void neighbors(int n, int images, int width, float cutoff2,
                          const float3 *pos, const float3 *image, const int64_t *length,
                          int64_t *edges, float3 *vectors, int *status, bool per_slot) {
    int i = blockIdx.x, b = i / n, lane = threadIdx.x;
    float3 center = pos[i];
    int count = 0;
    int end = n * length[b];
    for (int base=0; base<end; base+=32) {
        int k = base + lane, src = b*n + k%n;
        float3 d{};
        bool valid = k < end && k != i%n;
        if (valid) {
            float3 r = pos[src], t = image[b*images+k/n];
            d = make_float3(r.x+t.x-center.x, r.y+t.y-center.y, r.z+t.z-center.z);
            float r2 = d.x*d.x+d.y*d.y+d.z*d.z;
            valid = r2 < cutoff2;
            if (r2 == 0.f) atomicExch(status+2, 1);
        }
        unsigned mask = __ballot_sync(0xffffffff, valid);
        int index = count + __popc(mask & ((1u<<lane)-1));
        if (valid && index < width) {
            edges[i*width+index] = src;
            vectors[i*width+index] = d;
        }
        count += __popc(mask);
    }
    if (count > width && lane == 0) atomicMax(status+(per_slot ? 4+b : 1), count);
    for (int j=count+lane; j<width; j+=32) {
        edges[i*width+j] = -1;
        vectors[i*width+j] = make_float3(0,0,0);
    }
}

extern "C" int build_edges(cudaStream_t stream, int slots, int n, int images, int width,
                           float cutoff, const float3 *pos, const float3 *image,
                           const int64_t *length, int64_t *edges, float3 *vectors, int *status) {
    neighbors<<<slots*n,32,0,stream>>>(n, images, width, cutoff*cutoff,
                                         pos, image, length, edges, vectors, status, false);
    return cudaGetLastError();
}

extern "C" int build_opt_edges(cudaStream_t stream, int slots, int n, int images, int width,
                           float cutoff, const float3 *pos, const float3 *image,
                           const int64_t *length, int64_t *edges, float3 *vectors, int *status) {
    neighbors<<<slots*n,32,0,stream>>>(n, images, width, cutoff*cutoff,
                                         pos, image, length, edges, vectors, status, true);
    return cudaGetLastError();
}

__device__ float3 sub(float3 a, float3 b) {
    return make_float3(a.x-b.x, a.y-b.y, a.z-b.z);
}
__device__ float3 add(float3 a, float k, float3 b) {
    return make_float3(a.x+k*b.x, a.y+k*b.y, a.z+k*b.z);
}
__device__ float dot(float3 a, float3 b) {
    return a.x*b.x+a.y*b.y+a.z*b.z;
}

// All lanes participate, including fixed and padded atoms (zero contribution).
template<bool maximum=false>
__device__ float reduce(float x) {
    __shared__ float warp[32];
    int tid = threadIdx.x, lane = tid%32;
    for (int k=16; k; k/=2) {
        float y = __shfl_down_sync(0xffffffff, x, k);
        x = maximum ? fmaxf(x,y) : x+y;
    }
    __syncthreads();
    if (!lane) warp[tid/32] = x;
    __syncthreads();
    x = lane < blockDim.x/32 ? warp[lane] : 0;
    for (int k=16; k; k/=2) {
        float y = __shfl_down_sync(0xffffffff, x, k);
        x = maximum ? fmaxf(x,y) : x+y;
    }
    return __shfl_sync(0xffffffff, x, 0);
}

__device__ float norm2(float3 x, int component) {
    return component ? fmaxf(x.x*x.x, fmaxf(x.y*x.y,x.z*x.z)) : dot(x,x);
}

// One block per slot, one thread per atom. Previous accepted position/force
// and circular (s,y) history are local to this slot, reset on task replacement.
__global__ void lbfgs(int tasks, int n, int m, int limit, int component,
                      float tol, float maxstep, float alpha,
                      int64_t *ids, int *status, const float3 *initial, const bool *fixed,
                      float3 *pos, const double *energy, const float3 *forces,
                      int *state, double *old_e, float3 *old_x, float3 *old_f,
                      float3 *s, float3 *y, float *rho, float *coeff,
                      float3 *final_x, double *final_e, float3 *final_f, int *stats,
                      float *final_stress, const float *stress) {
    int b = blockIdx.x, a = threadIdx.x, i = b*n+a;
    __shared__ int id, next, steps, used, head, retries, calls, overflow;
    __shared__ double last;
    if (!a) {
        id = ids[b];
        overflow = status[4+b];
        steps = state[5*b];
        used = state[5*b+1];
        head = state[5*b+2];
        retries = state[5*b+3];
        calls = state[5*b+4]+1;
        last = old_e[b];
    }
    __syncthreads();
    if (id < 0) return;
    int j = id*n+a;
    bool mobile = a < n && !fixed[j];
    float3 zero{}, f = mobile ? forces[i] : zero;
    float3 x = a < n ? pos[i] : zero;
    double e = energy[b];
    if (!overflow && (!isfinite(e) || (a < n && !isfinite(dot(forces[i],forces[i]))))) atomicExch(status+2,2);
    float peak = sqrtf(reduce<true>(norm2(f,component)));
    bool reject = steps && e > last + 0.00005;
    if (!overflow && reject && retries < 8) {
        if (mobile) pos[i] = add(old_x[i],.5f,sub(x,old_x[i]));
        if (!a) {
            state[5*b+3] = retries+1;
            state[5*b+4] = calls;
        }
        return;
    }
    if (overflow || peak <= tol || steps >= limit) {
        if (stress && a < 9) final_stress[9*id+a] = stress[9*b+a];
        if (a < n) {
            final_x[j] = x;
            final_f[j] = forces[i];
        }
        if (!a) {
            final_e[id] = e;
            // Negative steps mark discarded results. The host retries only these IDs.
            stats[2*id] = overflow ? -overflow : steps;
            status[4+b] = 0;
            stats[2*id+1] = calls;
            atomicAdd(status,1);
            next = atomicAdd(status+3,1);
            ids[b] = next < tasks ? next : -1;
            for (int k=0; k<5; ++k) state[5*b+k]=0;
        }
        __syncthreads();
        if (a < n) pos[i] = initial[(next < tasks ? next : 0)*n+a];
        return;
    }

    int count = used, cursor = head;
    if (reject) count = 0;
    if (steps && !reject) {
        float3 dx = mobile ? sub(x,old_x[i]) : zero;
        float3 dy = mobile ? sub(old_f[i],f) : zero;
        float sy = reduce(dot(dx,dy));
        if (sy > 1.e-12f) {
            int h = b*m+cursor;
            if (a<n) {
                s[h*n+a] = dx;
                y[h*n+a] = dy;
            }
            if (!a) rho[h] = 1.f/sy;
            count = min(count+1,m);
            cursor = (cursor+1)%m;
        }
    }
    __syncthreads();
    float3 q = f;
    for (int k=1; k<=count; ++k) {
        int h=b*m+(cursor+m-k)%m;
        float v = rho[h]*reduce(a<n ? dot(s[h*n+a],q) : 0);
        if (!a) coeff[h]=v;
        if (a<n) q = add(q,-v,y[h*n+a]);
    }
    q = add(zero,1.f/alpha,q);
    __syncthreads();
    for (int k=count; k>0; --k) {
        int h=b*m+(cursor+m-k)%m;
        float v = rho[h]*reduce(a<n ? dot(y[h*n+a],q) : 0);
        if (a<n) q = add(q,coeff[h]-v,s[h*n+a]);
    }
    float slope = reduce(dot(f,q));
    if (!(slope>0) || !isfinite(slope)) {
        q = add(zero,1.f/alpha,f);
        count = 0;
    }
    float scale = maxstep/fmaxf(maxstep,sqrtf(reduce<true>(dot(q,q))));
    if (mobile) {
        old_x[i]=x;
        old_f[i]=f;
        pos[i]=add(x,scale,q);
    }
    if (!a) {
        old_e[b]=e;
        state[5*b]=steps+1;
        state[5*b+1]=count;
        state[5*b+2]=cursor;
        state[5*b+3]=0;
        state[5*b+4]=calls;
    }
}

extern "C" int update(cudaStream_t stream, int slots, int tasks, int n, int m,
                       int limit, int component, float tol, float maxstep, float alpha,
                       int64_t *ids, int *status, const float3 *initial, const bool *fixed,
                       float3 *pos, const double *energy, const float3 *forces,
                       int *state, double *old_e, float3 *old_x, float3 *old_f,
                       float3 *s, float3 *y, float *rho, float *coeff,
                       float3 *final_x, double *final_e, float3 *final_f, int *stats,
                      float *final_stress, const float *stress) {
    lbfgs<<<slots,((n+31)/32)*32,0,stream>>>(tasks,n,m,limit,component,tol,maxstep,alpha,
        ids,status,initial,fixed,pos,energy,forces,state,old_e,old_x,old_f,s,y,rho,coeff,
        final_x,final_e,final_f,stats,final_stress,stress);
    return cudaGetLastError();
}
