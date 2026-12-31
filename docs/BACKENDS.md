# 0.8.3 计算后端

[实验性 DPA3 后端与任务头配置](DPA3.md)

[EquiformerV2 安装与配置](#eqv2)

## HPNN 和 TurboMACE

兼容的 .pth 模型可显式选择 [HPNN2](HPNN2.md) 启用 CUDA 径向样条插值。原版 HPNN 仍为默认选择。
原生 D3 的外部参数配置见[安装说明](../INSTALL.md)。


| 路径 | HPNN | TurboMACE 0.1.1 |
|---|---|---|
| 输入 | 可信 SphConv3 .pth | 预先导出的 .tmace |
| 单点、批量能量、力、应力 | 支持 | 支持 |
| 固定晶胞弛豫 | 原有 CUDA 队列 | TurboMACE LBFGS，力范数收敛 |
| 多表面、碳空位、吸附物生成和识别、反应能筛选 | 支持 | 支持 |
| GPU 张量、两点和四点频率、MODECAR | 支持 | 支持 |
| D3 | CC 原生 LASP-D3 | CC-D3 fast 或 reference |
| FS 配对、CI-NEB、Dimer、Auto-TS、双下坡 | 支持 | 支持（CUDA） |
| 增强采样 | 沿用原流程 | 尚未接入 |

## 安装

按照 [安装说明](../INSTALL.md) 从本仓库构建。内置 TurboMACE 推理核心使用独立模块 `catpipe_turbomace`。原始 MACE 检查点应先在另一个安装了上游导出工具的环境中转换，例如

```bash
turbomace-export model.model -o model.tmace
```

## 命令与项目

```bash
catpipe init co-mace --template co --surface surface.vasp --model model.tmace
catpipe check -c co-mace/catpipe.toml --single-point
catpipe run -c co-mace/catpipe.toml --stage prepare
catpipe resume -c co-mace/catpipe.toml --stage filter
catpipe resume -c co-mace/catpipe.toml --stage search
catpipe predict model.tmace input.arc points.npz --batch-size 32
catpipe relax model.tmace input.arc optimized.arc --fix-mode percent --fix-below 0.30 --fmax 0.05
```

GUI 项目准备页选择模型，按训练参考选择 D3，在计算与进度页选择表面与物种、反应能筛选或 TS 搜索，点击分阶段运行。编号菜单 03 选择模型、04 核对色散，18 验证单点，19 分阶段执行。多表面清单沿用相同 TOML，运行 `catpipe surfaces surfaces.json --stage prepare`。续算加 `--resume`。普通 run 默认执行到 search，需 CUDA 及 nvcc。已有项目切换模型时必须另选结果目录，避免混用能量和检查点。

```toml
[calculator]
backend = "turbomace"
model = "model.tmace"
device = "cuda:0"
batch_size = 32
dispersion = "none"
```

省略 backend 或填写 auto 时按扩展名选择。只有 .tmace 会自动选择 TurboMACE。显式选择和扩展名冲突时拒绝启动。整数 batch_size 是并发上限，TurboMACE 的 "auto" 让弛豫器按显存调度，单点输入每次最多提交 64 帧，底层可继续拆分。不同训练参考能和色散约定的模型须分别验证。

## Python

```python
from catpipe_engine import create_engine
from ase.io import read

engine = create_engine("model.tmace", batch_size=32)
frames = read("input.arc", index=":", format="dmol-arc")
predictions = engine.calculate_batch(frames)
relaxed = engine.optimize(frames, fix_mode="percent", fix_below=0.3, fmax=0.05)
```

旧 Engine 构造器保留 HPNN 行为。create_engine 两个后端均支持 calculate、calculate_batch、optimize、optimize_catpipe。计算返回每帧总能 eV、原子力 eV/Å 和应力 eV/Å³（xx yy zz yz xz xy）。弛豫使用 NoCell，冻结原子与 ASE FixAtoms、显式编号或高度规则合并。对受约束的弛豫结果额外批量复算一次，保留固定原子的原始力，收敛只看活动原子。每个受约束终点的 evaluations 已计入这次调用。该接口使用 TurboMACE 自身的批量驱动，尚未将其接入 HPNN 的 CUDA Graph 搜索队列。

## TurboMACE 与 CC-D3

新 .tmace 项目仍默认关闭色散。若训练参考需要补加 D3，在项目 TOML 里使用

```toml
[calculator]
model = "model.tmace"
device = "cuda:0"
dispersion = "d3"
d3_backend = "auto"
d3_damping = "zero"
```

- CUDA 的 auto 使用 CC-D3 fast，reference 使用 CC 参考内核。要求 nvcc、三维周期性、右手晶胞和原子序数 1–94。本版本的 CPU 推理不支持附加色散，请在 CPU 上显式关闭 D3。更改色散实现要用新输出目录。
- Python 通过 `create_engine("model.tmace", d3=True)` 启用。CLI 单项工具使用 `--d3 --d3-backend fast`，BJ 可追加 `--d3-damping bj`。GUI 和编号菜单沿用同一配置。
- 使用 CC-D3 时，TurboMACE 模型内部色散关闭。单点、频率、CI-NEB、Dimer、双下坡和弛豫使用同一色散内核。固定晶胞 LBFGS 在每步约束投影前加入色散能和力，批次换入结构后刷新几何索引。弛豫适配使用 TurboMACE 0.1.1 的内部 evaluator 接口，升级依赖时需复测。搜索过程中跳过无需使用的应力。



<a id="eqv2"></a>

## EquiformerV2 CUDA inference (FAIR-Chem V1)

Use an explicit `backend = "eqv2"` and a trusted legacy single-head checkpoint.
A generic .pt file does not identify a model. The loader requires
`config.model_attributes`, a matching state dictionary, periodic on-the-fly
graphs, direct forces and separate scalar target and force normalizers.
Hydra checkpoints, UMA and other model families are outside this interface.

| Tested model | Layers | L/M | Official weights |
|---|---:|---:|---|
| OC20 All+MD 31M | 8 | 4/2 | [31M](https://dl.fbaipublicfiles.com/opencatalystproject/models/2023_06/oc20/s2ef/eq2_31M_ec4_allmd.pt) |
| OC20 2M 83M | 12 | 6/2 | [83M](https://dl.fbaipublicfiles.com/opencatalystproject/models/2023_06/oc20/s2ef/eq2_83M_2M.pt) |
| OC20 All+MD 153M | 20 | 6/3 | [153M](https://dl.fbaipublicfiles.com/opencatalystproject/models/2023_06/oc20/s2ef/eq2_153M_ec4_allmd.pt) |
| OC22 121M | 18 | 6/2 | [121M](https://dl.fbaipublicfiles.com/opencatalystproject/models/2023_10/oc22/s2ef/eq2_121M_e4_f100_oc22_s2ef.pt) |

The default `EQV2_MODE=auto` selects kernels by harmonic layout, projection
sizes, activation and grid, independent of the checkpoint filename or layer
count. The packed kernels expect 128 sphere channels, eight heads and an
18×18 grid. Other compatible V1 architectures and unavailable CUDA compilers
trigger a warning and fall back to FAIR-Chem PyTorch on the GPU. Invalid
weights and numerical failures propagate. Set `EQV2_MODE=packed` to require
the optimized path or `EQV2_MODE=reference` for unmodified FAIR-Chem inference.
The Python equivalent is `create_engine(path, backend="eqv2", eqv2_mode="auto")`.
Inspect `engine.eqv2_mode` and `engine.architecture` after loading.

Run the optional parity test in the overlay environment described below.
It compares two-frame batches on perturbed Cu slabs before and after graph replay.
Separate checkpoint paths with colons on Linux. Larger models may need a smaller
batch size, especially for frequency calculations.

```bash
EQV2_TEST_MODELS=/path/to/31.pt:/path/to/153.pt python -m pytest -q tests/test_eqv2.py
```

```toml
[calculator]
backend = "eqv2"
model = "/path/to/eq2_31M_ec4_allmd.pt"
device = "cuda:0"
batch_size = 4
dispersion = "none"
```

Install the following into an isolated overlay for a CUDA 12.8 CC environment
with PyTorch 2.9.1, ASE, nvcc and the existing CC dependencies. Run from a
dedicated process. The inference loader imports the legacy model modules
without initializing the FAIR-Chem training framework.

```bash
python -m pip install --target=overlay --no-deps fairchem-core==1.10.0 torch-geometric==2.6.1 e3nn==0.5.6 opt_einsum_fx opt_einsum timm==0.9.16 einops lmdb numpy==1.26.4 torchvision==0.24.1
python -m pip install --target=extra pyyaml aiohttp psutil huggingface-hub
export PYTHONPATH="$PWD/src:$PWD/overlay:$PWD/extra"
python -m catpipe_app check -c catpipe.toml --single-point
python -m catpipe_app run -c catpipe.toml
```

The FP32 adapter supports fixed cells, direct forces, LBFGS, CI-NEB, Dimer,
finite differences and reaction campaigns. Stress is unavailable. Use uniform
periodic axes within a batch, one calculator per process and no additional
D3. The CUDA graph is shape-specific. The batch limit also applies to internal
image and displacement batches. OC20 and OC22 have different energy conventions.
The OC22 reference terms are applied by FAIR-Chem according to checkpoint
flags. Do not compare absolute energies across checkpoints.
Compare barriers within one composition and cell. For exploratory searches
set search.energy_filter to "off" unless the separate slab and species energy
references have been validated. Inspect imaginary modes and connectivity
separately from optimizer convergence. No checkpoint is bundled.

Use this overlay only for EqV2 processes. It shadows the base NumPy version. The prediction CLI writes NaN for unsupported stress components. Reference implementation and weights are available from [FAIR-Chem](https://github.com/FAIR-Chem/fairchem).
