# OC20NEB reaction search with two backends · 双后端反应搜索

**CatPipe CUDA v0.8.3** · [中文说明](README.zh-CN.md) · [Setup and weights](#setup-and-weights)

With Python 3.10+, install the dependencies using `python -m pip install ase 'tomli>=2; python_version < "3.11"'`, then run `python test_inputs.py` offline in this folder. No GPU or checkpoint is needed.

在本目录运行上述命令即可离线检查两种后端的 14 个案例，无需 GPU 或模型权重。

Start with a slab and a reaction. CatPipe relaxes the slab, generates and identifies adsorbates, builds and pairs endpoints, then searches with CI-NEB and Dimer. A **Verified** result passes the model's local vibrational test and connects to the target species on downhill relaxation. It does not establish the same adsorption site, saddle, or barrier as DFT.

The default six cases were selected because EquiformerV2 verified them in an earlier run. Eight additional cases were selected for small slabs and reaction diversity, with local MatPES-PBE references only. These are reproducibility examples. Do not extrapolate success rates to OC20NEB or rank model accuracy from this selection.

## Results

![Energy profiles on the same eight DFT images](profiles.png)

Both backends scored the same **112 DFT-labelled geometries** in the public 0.8.1 build. The 14 cases include the six selected on prior EqV2 success. The comparison is descriptive and does not establish training-set independence.

| Fixed-path metric, 14 cases | EquiformerV2 | TurboMACE + MatPES-PBE |
|---|---:|---:|
| Mean centered energy MAE (eV) | 0.035 | 0.149 |
| Mean adsorbate force component MAE (eV/Å) | 0.023 | 0.223 |
| Same highest interior image as DFT | 14/14 | 8/14 |

[Per-image energies](images.csv) and [path metrics](profiles.csv) use the last eight interior images, numbered 1–8. In all 14 trajectories we found no endpoint energy labels in any iteration. Each curve is shifted to its own first **interior** image. `rise` is its maximum above that image, **not an activation barrier**. For centered MAE we subtract each curve's own mean before taking the mean absolute difference. Force MAE uses all Cartesian components on tag-2 atoms. Cases have equal weight.

### Independent searches

[Search outcomes](reference.csv) and [geometry and energy comparison](saddles.csv) come from searches without DFT endpoints. The numbers below are from each backend's own verified IS–TS–FS triplet. They may involve different sites. TS−IS and FS−IS refer to the energies in that triplet, not the global minimum. A dash means no Verified triplet.

| Case | Reaction | DFT peak bond (Å) | EqV2 TS bond (Å) | MatPES TS bond (Å) | EqV2 TS−IS (eV) | MatPES TS−IS (eV) |
|---|---|---:|---:|---:|---:|---:|
| 9943_100-1 | CH → C + H | 1.606 | 1.591 | 1.568 | 0.541 | 0.786 |
| 11043_111-2 | NH → N + H | 1.377 | 1.292 | 1.393 | 0.478 | 0.944 |
| 4057_222-1 | NH₂ → NH + H | 1.383 | 1.454 | 1.415 | 1.413 | 0.753 |
| 1944_222-1 | NH → N + H | 1.351 | 1.405 | 1.332 | 0.679 | 0.893 |
| 1173_100-1 | CH₂ + N → CH + NH | 2.826 | 1.560 | — | 0.790 | — |
| 289_100-0 | CH₂CO → CH₂ + CO | 4.000 | 2.128 | 2.207 | 0.898 | 0.989 |

Bond lengths use the minimum image and the longer donor–H distance when two H atoms are present. For 1173 the transferring H is already 2.78 Å from C in DFT image 1. The MatPES search exhausted eight pairs and returned Good with mismatched downhill products. For 289 the DFT C–C distance is already 2.66 Å in image 1. These two DFT maxima should not be interpreted as direct bond-breaking saddle geometries.

Across all 14 local MatPES-PBE searches, 12 were Verified, one was Good only and one exhausted the budget. The paired sample yielded six Verified searches with EqV2 (by selection) and five with MatPES-PBE. On a second surface, Au–Sc (2720_100-0), MatPES-PBE verified the CH₂ + N transfer that gave Good on Ni–Zn (1173_100-1). For 7600_211-2 the search exhausted its 12-pair budget. These are useful checks of different termination states.

## Setup and weights

Use a Linux or WSL2 CUDA environment with CatPipe CUDA 0.8.3 installed from the [project installation guide](https://github.com/Epikurz/catpipe-cuda/blob/v0.8.3/INSTALL.md). Run the commands below in this directory. The model files are external and remain subject to their upstream terms.

| Backend | Original checkpoint | Source |
|---|---|---|
| eqv2 | [EquiformerV2 31M OC20 S2EF All+MD](https://dl.fbaipublicfiles.com/opencatalystproject/models/2023_06/oc20/s2ef/eq2_31M_ec4_allmd.pt) | [FAIR-Chem](https://github.com/facebookresearch/fairchem/blob/main/docs/catalysts/models.md) |
| turbomace | [MACE MatPES-PBE-0](https://github.com/ACEsuit/mace-foundations/releases/download/mace_matpes_0/MACE-matpes-pbe-omat-ft.model) | [ACEsuit release](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_matpes_0) |

```bash
python test_inputs.py
bash models.sh both
```

**Licensing.** [MatPES-PBE is distributed under ASL](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_matpes_0). Review the [academic non-commercial terms](https://github.com/gabor1/ASL/blob/main/ASL.md) before downloading or converting. Treat exported weights under the same restrictions. [FAIR-Chem distinguishes checkpoint licenses from the code license](https://github.com/facebookresearch/fairchem#license). No redistribution rights for either checkpoint are granted here.

The script saves both files under `models/` and verifies their SHA-256 digests. Use `eqv2` or `turbomace` in place of `both` to download just one. Manually downloaded files can be placed in that directory under their original names and checked with the same script.

### TurboMACE

Convert the verified MACE checkpoint in a separate [TurboMACE export](https://github.com/SMTG-Bham/TurboMACE) environment. The public CatPipe build includes the inference core. Only load trusted checkpoints.

```bash
python -m venv models/export-env
models/export-env/bin/python -m pip install 'turbomace[export]==0.1.1' 'mace-torch==0.3.14'
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 models/export-env/bin/turbomace-export \
  models/MACE-matpes-pbe-omat-ft.model -o models/MACE-matpes-pbe-omat-ft.tmace

# In the CatPipe environment
python run.py turbomace --case 9943_100-1 --out runs/smoke
python run.py turbomace
python run.py turbomace --set extra
```

### EquiformerV2

Follow [the EqV2 dependency instructions](https://github.com/Epikurz/catpipe-cuda/blob/v0.8.3/docs/BACKENDS.md#eqv2) from the repository root. Set absolute paths to the two overlay directories **only for EqV2**. Use the original .pt file directly.

```bash
CC_ROOT="${CC_ROOT:-$(cd ../.. && pwd)}"
PYTHONPATH="$CC_ROOT/overlay:$CC_ROOT/extra" python run.py eqv2 --case 9943_100-1 --out runs/smoke
PYTHONPATH="$CC_ROOT/overlay:$CC_ROOT/extra" python run.py eqv2
```

For an extracted standalone package set CC_ROOT to your CatPipe checkout. Run one command at a time on the same GPU. Select a card with `CUDA_VISIBLE_DEVICES`. Use `--model FILE` for a different checkpoint location. Changing weights changes the experiment.

## Reproduction and interpretation

- `--set paired` is the default. `--set all` runs all 14. Repeat `--case ID` for a subset. Each case runs in a new process. To inspect inputs without a GPU, use `python run.py eqv2 --prepare-only --out runs/preview`.
- Each run creates `<out>/<backend>/<case>/` with its TOML, inputs, console.log and run directory. Existing cases are never overwritten. Choose a new output directory for reruns.
- Both backends use fixed tag-0 atoms, automatic adsorption regions, no vacancy generation, no added D3, 0.05 eV/Å relaxation tolerance, at most 500 optimization steps, no reaction energy filter, up to 12 pairs and a target of one distinct Verified group. Batches are 4 for EqV2 and 16 for TurboMACE.
- Inspect `<out>/<backend>/summary.csv` alongside [reference.csv](reference.csv). For a verified saddle see `run/*/*/best_verified/result.json`, `IS_TS_FS.arc` and `MODECAR`. Frequencies are signed cm⁻¹ and Dimer maximum forces are in eV/Å. Good alone does not establish downhill connectivity. Missing values are left blank.
- A completed search may exhaust the pair queue. Use `--require-verified` for a strict exit code. Numerical noise, GPU kernels and changes in candidate ordering can change the number of attempts or the selected saddle. Absolute energies have different references across the backends.
- The EquiformerV2 search references are archived runs. A local check of 9943_100-1 with the public code also reached Verified on both backends. The local MatPES-PBE references used the development build with upstream TurboMACE 0.1.1 on an RTX 4060 Laptop GPU. The public build vendors the inference core. These results are observations, not exact numerical acceptance thresholds.

## Optional fixed-path evaluation

Only this separate evaluation reads the original DFT images. Download the [official ASE trajectory archive](https://dl.fbaipublicfiles.com/opencatalystproject/data/oc20neb/oc20neb_dft_trajectories_04_23_24.tar.gz) and run the following after preparing both models. Use the same CC_ROOT as above.

```bash
archive=oc20neb_dft_trajectories_04_23_24.tar.gz
echo "52af34a93758c82fae951e52af445089  $archive" | md5sum -c -
python paths.py extract --archive "$archive"
python paths.py turbomace
PYTHONPATH="$CC_ROOT/overlay:$CC_ROOT/extra" python paths.py eqv2
```

The output in `runs/paths` contains the 14 final image sets and two prediction tables. This evaluation disables TurboMACE radial spline tables to avoid rebuilding them for each chemical composition.

## Data provenance

[FAIR Chemistry OC20NEB](https://facebookresearch.github.io/fairchem/oc20neb/), Wander et al., [CatTSunami](https://arxiv.org/abs/2405.02078), DFT trajectories released 2024-04-23, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [cases.json](cases.json) identifies each original trajectory. We removed tag-2 atoms from the first image, preserved the cell metric, atom order and tag-0 constraints, standardized cell orientation, centered the slab along z, wrapped in-plane coordinates, converted to VASP format and mapped the reactions to CatPipe species. The slab can retain adsorbate-induced distortions. No DFT endpoints, TS coordinates, labels or reaction vectors are supplied to the search. Keep attribution with the adapted data.
