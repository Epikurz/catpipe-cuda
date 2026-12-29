# Third-party notices

The original portions of CatPipe CUDA are provided under [Apache-2.0](LICENSE). The MIT licenses reproduced in this distribution continue to cover the third-party components described below. Retain the notices and applicable license texts with distributions of covered material.

## TurboMACE 0.1.1

Copyright (c) 2026 TurboMACE contributors

[Upstream source](https://github.com/SMTG-Bham/TurboMACE/tree/c6526bf5cf46817733879d64170750d167bf3d3b) · [MIT license](third_party/turbomace/LICENSE) · [Integration notes](third_party/turbomace/UPSTREAM.md)

This project includes a modified subset of TurboMACE source for inference, neighbor lists and relaxation. It builds a private Python module. The original distribution includes third-party dispersion reference data subject to additional terms. This distribution excludes those data, the original D3/D4 implementation, the diagnostics model, trained weights and binary wheels. See the [upstream notices](third_party/turbomace/THIRD_PARTY_NOTICES.md) for context on the full upstream package.

## LASP-D3

Copyright (c) 2025 Lipid

[Upstream source](https://github.com/LipidL/LASP-D3/tree/ef0fa8f8bf756dbfe73eac1f3cd2f0396a6d8d3a) · [MIT license](src/catpipe_engine/cuda/LICENSE)

CatPipe CUDA adapts LASP-D3 CUDA code for batched calculations with PyTorch device pointers and streams. The modified code includes [kernels.cuh](src/catpipe_engine/cuda/kernels.cuh). Users must separately supply a compatible native D3 parameter table.

## nanobind

The native extension links the nanobind runtime at build time. The [nanobind license](third_party/nanobind/LICENSE) from the tested build is included for binary redistributors. When changing the build dependency, verify the license of the version used.

## External components

Python, BLAS, CUDA and build dependencies are obtained separately. Their terms apply to their respective components. See [pyproject.toml](pyproject.toml) and [installation instructions](INSTALL.md). Users supply their own trained models. The ideal bcc Fe(100) example was generated with ASE.

## EquiformerV2 and FAIR-Chem

The optional OC20 inference adapter uses the EquiformerV2 implementation
distributed by FAIR-Chem 1.10.0. See the [EquiformerV2 MIT notice](src/catpipe_engine/eqv2/LICENSE)
and [FAIR-Chem](https://github.com/FAIR-Chem/fairchem). The periodic-neighbor
and rotation routines follow the upstream conventions. FAIR-Chem, e3nn,
model weights and datasets are external and subject to their respective terms.

Copyright (c) Meta, Inc. and its affiliates.
The MIT permission and warranty terms reproduced in the linked MIT notice
also apply to material derived from FAIR-Chem.

## OC20NEB adsorbate fragments

The 25 additional molecular coordinate sets in the adsorbate library are
adapted from [OC20NEB](https://facebookresearch.github.io/fairchem/oc20neb/)
by Wander et al., [CatTSunami](https://arxiv.org/abs/2405.02078),
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Source records and modifications](docs/OC20_ADS.md) identify the selected
endpoints, periodic unwrapping, translation and extracted bond graphs.

## OC20NEB search examples

The 14 slab inputs and DFT path values in [the dual-backend benchmark](benchmarks/oc20neb/README.md)
are adapted from [OC20NEB](https://facebookresearch.github.io/fairchem/oc20neb/),
Wander et al., [CatTSunami](https://arxiv.org/abs/2405.02078), under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The benchmark lists source trajectories, modifications and energy references.
The externally downloaded MatPES-PBE and EquiformerV2 weights are not part of
this distribution. See the benchmark for upstream terms.
