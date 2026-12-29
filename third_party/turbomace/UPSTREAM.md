# TurboMACE source subset

- [TurboMACE 0.1.1](https://github.com/SMTG-Bham/TurboMACE/tree/c6526bf5cf46817733879d64170750d167bf3d3b) at commit `c6526bf5cf46817733879d64170750d167bf3d3b`
- [MIT license](LICENSE) and [upstream notices](THIRD_PARTY_NOTICES.md)
- Modified by Huabo Zhao for CatPipe CUDA

This directory is a source subset for building CatPipe CUDA, not an independently installable TurboMACE distribution. The upstream notices describe the complete upstream distribution. Links to omitted data have been redirected to the pinned upstream repository.

The CMake project builds a single private extension for CPU and optionally CUDA. Extra CPU variants, LAMMPS, HIP, Metal and upstream D3/D4 dispersion are disabled. The shared math header `cpp/src/fourier_d3/fd3_math.hpp` is required by mesh and polarization kernels. It contains no dispersion tables. The CPU convolution header uses the existing conversion fallback on GCC 11.

The Python runtime lives under `python/catpipe_turbomace`. The build and loader use this private namespace. Optional standalone workflows, domain decomposition, dynamics drivers, model export and upstream data packages have been omitted. CatPipe CUDA provides its own adapter and D3 interface. Use the public CatPipe interfaces for inference and optimization.

See [the file manifest](FILES.tsv) for original paths, upstream hashes and local changes. Review dependency licenses and rerun CPU and GPU tests before updating the snapshot.
