// Batched PyTorch device-pointer interface. All allocations belong to PyTorch.
#define SMOOTH_CUTOFF_CN
#include "kernels.cuh"

constexpr int elements = 95;
constexpr float cutoff = 46.4758f;
constexpr float bohr = 0.52917726f;

__global__ void prepare(device_data_t *data, atom_t *atoms, uint16_t *types,
                        float *table, float *scratch, int n,
                        const int64_t *ptr, const int64_t *z, const float *pos,
                        const float *cell, const int64_t *bias, float *energy,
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
        a.x = pos[3*j] / bohr;
        a.y = pos[3*j+1] / bohr;
        a.z = pos[3*j+2] / bohr;
        atoms[j] = a;
    }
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
    d.coordination_numbers = scratch + start;
    d.dE_dCN = scratch + n + start;
    d.dCN_dr = scratch + 2*n + 3*start;
    d.energy = energy + start;
    d.forces = forces + 3*start;
    d.stress = stress ? stress + 9*b : nullptr;
    data[b] = d;
}

extern "C" size_t workspace_bytes(int n, int b) {
    return b*sizeof(device_data_t) + n*(sizeof(atom_t) + sizeof(uint16_t));
}

extern "C" int batch_d3(cudaStream_t stream, int n, int b, int xc, int damping,
                         device_data_t *data, float *table, float *scratch,
                         const int64_t *ptr, const int64_t *frame, const int64_t *z,
                         const float *pos, const float *cell, const int64_t *bias,
                         float *energy, float *forces, float *stress) {
    auto atoms = reinterpret_cast<atom_t *>(data+b);
    auto types = reinterpret_cast<uint16_t *>(atoms+n);
    prepare<<<b,128,0,stream>>>(data, atoms, types, table, scratch, n, ptr, z, pos,
                                cell, bias, energy, forces, stress, FUNCTIONAL_PARAMS[xc],
                                static_cast<damping_type_t>(damping));
    coordination_number_kernel<<<n,256,0,stream>>>(data,frame,ptr);
    if (stress) {
        two_body_kernel<true><<<n,256,0,stream>>>(data,frame,ptr);
        three_body_kernel<true><<<n,256,0,stream>>>(data,frame,ptr);
    } else {
        two_body_kernel<false><<<n,256,0,stream>>>(data,frame,ptr);
        three_body_kernel<false><<<n,256,0,stream>>>(data,frame,ptr);
    }
    return cudaGetLastError();
}
