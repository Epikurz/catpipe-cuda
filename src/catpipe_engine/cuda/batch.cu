// Batched PyTorch device-pointer interface. All allocations belong to PyTorch.
// Standard D3 coordination numbers use the specified radius without LASP tapering.
#include "kernels.cuh"

constexpr int elements = 95;
constexpr float cutoff = 46.4758f;
constexpr double bohr = 0.5291772105638411;

__global__ void prepare(device_data_t *data, atom_t *atoms, uint16_t *types,
                        float *table, float *scratch, int n,
                        const int64_t *ptr, const int64_t *z, const double *pos,
                        const double *cell, const double *inv, double *wrapped, const int64_t *bias, float *energy,
                        float *forces, float *stress, functional_params_t params,
                        damping_type_t damping) {
    int b = blockIdx.x;
    int start = ptr[b];
    int count = ptr[b+1] - start;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        int j = start + i;
        atom_t a{};
        a.original_index = i;
        a.element = types[j] = z[j];
        double shift[3];
        #pragma unroll
        for(int k=0;k<3;++k){
            auto v=inv+9*b+k;
            shift[k]=floor(pos[3*j]*v[0]+pos[3*j+1]*v[3]+pos[3*j+2]*v[6]);
        }
        #pragma unroll
        for(int k=0;k<3;++k){
            auto v=cell+9*b+k;
            wrapped[3*j+k]=pos[3*j+k]-(shift[0]*v[0]+shift[1]*v[3]+shift[2]*v[6]);
        }
        a.x=wrapped[3*j]/bohr;
        a.y=wrapped[3*j+1]/bohr;
        a.z=wrapped[3*j+2]/bohr;
        energy[j]=0;
        scratch[22*n+j]=0;
        for(int k=0;k<3;++k)forces[3*j+k]=0;
        atoms[j] = a;
    }
    if(stress && threadIdx.x<9) stress[9*b+threadIdx.x]=0;
    if (threadIdx.x) return;
    device_data_t d{};
    d.num_atoms = count;
    d.num_elements = elements;
    d.atoms = atoms + start;
    d.atom_types = types + start;
    d.c6_stride_4 = 3;
    d.c6_stride_3 = 15;
    d.c6_stride_2 = 75;
    d.c6_stride_1 = 75 * elements;
    d.c6_ab_ref = table;
    d.r0ab = table + elements * elements * 75;
    d.rcov = d.r0ab + elements * elements;
    d.r2r4 = d.rcov + elements;
    for (int i=0; i<3; ++i) {
        d.max_cell_bias[i] = bias[3*b+i];
        for (int j=0; j<3; ++j) d.cell[i][j] = cell[9*b+3*i+j] / bohr;
    }
    d.workload_distribution_type = ALL_ITERATE;
    d.coordination_number_cutoff = d.cutoff = cutoff;
    d.damping_type = damping;
    d.functional_params = params;
    d.coordination_numbers = reinterpret_cast<double *>(scratch) + start;
    d.weights = reinterpret_cast<double *>(scratch)+n+10*start;
    d.dE_dCN = scratch + 22*n + start;
    d.dCN_dr = nullptr;
    d.energy = energy + start;
    d.forces = forces + 3*start;
    d.stress = stress ? stress + 9*b : nullptr;
    data[b] = d;
}

extern "C" size_t workspace_bytes(int n, int b) {
    return b*sizeof(device_data_t) + n*(sizeof(atom_t) + sizeof(uint16_t));
}

__global__ void finish(const int64_t *ptr,const float *e,float *f,float *s,double *out){
    constexpr double ha=27.211386024367243;
    int b=blockIdx.x;
    double sum=0.;
    for(int i=ptr[b]+threadIdx.x;i<ptr[b+1];i+=blockDim.x){
        sum+=e[i];
        for(int k=0;k<3;++k) f[3*i+k]*=float(ha/bohr);
    }
    if(s && threadIdx.x<9) s[b*9+threadIdx.x]*=float(ha/(bohr*bohr*bohr));
    __shared__ double partial[4];
    for(int d=16;d;d>>=1)sum+=__shfl_down_sync(0xffffffff,sum,d);
    if(threadIdx.x%32==0)partial[threadIdx.x/32]=sum;
    __syncthreads();
    if(threadIdx.x==0)out[b]=-ha*(partial[0]+partial[1]+partial[2]+partial[3]);
}

extern "C" int batch_d3(cudaStream_t stream, int n, int b, int xc, int damping,
                         device_data_t *data, float *table, float *scratch,
                         const int64_t *ptr, const int64_t *frame, const int64_t *z,
                         const double *pos, const double *cell, const int64_t *bias,
                         float *energy, float *forces, float *stress, const double *inv, double *wrapped, double *out) {
    auto atoms = reinterpret_cast<atom_t *>(data+b);
    auto types = reinterpret_cast<uint16_t *>(atoms+n);
    prepare<<<b,128,0,stream>>>(data, atoms, types, table, scratch, n, ptr, z, pos,
                                cell, inv, wrapped, bias, energy, forces, stress, FUNCTIONAL_PARAMS[xc],
                                static_cast<damping_type_t>(damping));
    coordination_number_kernel<<<n,256,0,stream>>>(data,frame,ptr,wrapped,cell);
#ifdef D3_FAST
    atom_weights<<<(n+127)/128,128,0,stream>>>(data,frame,ptr,n);
#endif
    if (stress) {
        two_body_kernel<true><<<n,256,0,stream>>>(data,frame,ptr);
        three_body_kernel<true><<<n,256,0,stream>>>(data,frame,ptr);
    } else {
        two_body_kernel<false><<<n,256,0,stream>>>(data,frame,ptr);
        three_body_kernel<false><<<n,256,0,stream>>>(data,frame,ptr);
    }
    finish<<<b,128,0,stream>>>(ptr,energy,forces,stress,out);
    return cudaGetLastError();
}
