// Use LibTorch's public graph API so capture owns a PyTorch allocator pool.
#include <ATen/cuda/CUDAGraph.h>
#include <cuda_runtime_api.h>
#include <exception>
#include <string>
#include <algorithm>

using Graph = at::cuda::CUDAGraph;
static thread_local std::string error;
#define CATCH catch(const std::exception &e) { error=e.what(); return error.c_str(); }

extern "C" const char *begin_graph(Graph **out) try {
    *out = new Graph();
    (*out)->capture_begin();
    return nullptr;
} CATCH

extern "C" const char *end_graph(Graph *graph) try {
    graph->capture_end();
    return nullptr;
} CATCH

extern "C" const char *release_graph(Graph *graph) try {
    delete graph;
    return nullptr;
} CATCH

// status: completed, largest overflowing row, invalid data, next task.
extern "C" const char *solve(Graph *graph, cudaStream_t stream, int *status,
                             int tasks, int interval, int limit, int *iterations) try {
    int host[4];
    for (int i=0; i<limit;) {
        int stop = std::min(limit, i+interval);
        for (; i<stop; ++i) graph->replay();
        cudaError_t err = cudaMemcpyAsync(host, status, sizeof(host), cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return cudaGetErrorString(err);
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return cudaGetErrorString(err);
        *iterations = i;
        if (host[1] || host[2] || host[0] == tasks) return nullptr;
    }
    return "CUDA queue exceeded its iteration bound";
} CATCH
