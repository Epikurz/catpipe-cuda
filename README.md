# CatPipe CUDA

**GPU workflows for surface reactions · 表面反应的 GPU 批量计算**

[Changes v0.8.4 · 更新说明](docs/RELEASE-0.8.4.md) · [Install · 安装](INSTALL.md) · [OC20NEB examples · 测试案例](benchmarks/oc20neb/README.md) · [Citation · 引用](CITATION.cff)

CatPipe CUDA starts from a surface and a reaction list. It relaxes candidate structures, pairs reactants with products, searches for transition states and checks where each downhill path ends. Use the command line, the interactive menu or the local GUI.

CatPipe CUDA 从表面结构和反应列表出发，批量弛豫候选构型，配对初末态，搜索过渡态，并检查沿虚频方向双向下坡后得到的物种。可使用命令行、交互菜单或本地图形工作台。

## What's new in v0.8.4 · 本版更新

This release fixes reactive atom tracking on slabs containing C, N, O or H. A periodic rolling sphere replaces alpha shapes for adsorption, dissociation and transfer. HPNN2 can now [benchmark your GPU and tune batch sizes by stage](docs/GPU_TUNING.md) with `batch_size = "auto"`.

本版修复了含 C、N、O、H 的 slab 中反应原子与基底原子混淆的问题。吸附、解离和转移默认采用周期滚动球算法替代 Alpha Shape。HPNN2 设置 `batch_size = "auto"` 后，可根据当前 GPU 的实测结果自动调节各阶段批量。

## OC20NEB examples · OC20NEB 测试案例

[Download 14 cases · 下载 14 个案例](https://github.com/Epikurz/catpipe-cuda/releases/download/v0.8.4/CatPipe-OC20NEB-v0.8.4.zip) · [English guide](benchmarks/oc20neb/README.md) · [中文指南](benchmarks/oc20neb/README.zh-CN.md) · [Search results · 搜索记录](benchmarks/oc20neb/reference.csv) · [DFT profiles · 路径对照图](benchmarks/oc20neb/profiles.png)

The source tree and standalone ZIP contain the same 14 cases. Each search starts from a bare slab and a reaction, without DFT endpoints. Six cases have search references for both EquiformerV2 and TurboMACE + MatPES-PBE. The other eight have search references for MatPES-PBE only.

源码和独立 ZIP 包含相同的 14 个案例。每次搜索从裸表面和反应式开始，无需提供 DFT 初末态。6 个案例提供 EquiformerV2 与 TurboMACE + MatPES-PBE 两套搜索记录，其余 8 个仅提供 MatPES-PBE 搜索记录。

### Check the inputs offline · 离线检查输入

With Python 3.10 or later, run the following from the repository root. If you extracted the standalone ZIP, open its top-level folder and skip the first line. These checks require no GPU or model weights.

使用 Python 3.10 或更新版本，在仓库根目录执行以下命令。若下载的是独立案例包，请进入解压后的顶层目录，跳过第一行。此步骤无需 GPU 或模型权重。

```bash
cd benchmarks/oc20neb
python -m pip install ase 'tomli>=2; python_version < "3.11"'
python test_inputs.py
python run.py eqv2 --case 9943_100-1 --prepare-only --out runs/preview
```

Inspect `runs/preview/eqv2/9943_100-1/` for the CH → C + H inputs. To run the search, follow the [backend setup](benchmarks/oc20neb/README.md#setup-and-weights) and choose a fresh output directory. Use `--set all` instead of `--case 9943_100-1` to run all 14 cases.

在 `runs/preview/eqv2/9943_100-1/` 中可查看 CH → C + H 的输入。实际搜索前请按[后端说明](benchmarks/oc20neb/README.zh-CN.md)准备模型和环境，并使用新的输出目录。将 `--case 9943_100-1` 换成 `--set all` 可运行全部 14 个案例。

> **Interpretation · 结果解读**<br>
> The six paired cases were selected after successful EquiformerV2 searches. They cannot estimate a dataset-wide success rate. The [112 fixed-path geometries](benchmarks/oc20neb/images.csv) have DFT labels for interior images only. The plotted energy rise cannot give a DFT activation barrier without endpoint energies.
>
> 6 个对照案例按既往 EquiformerV2 验证成功的结果选取，不能据此估计整个数据集的成功率。[112 个固定路径构型](benchmarks/oc20neb/images.csv)仅包含中间图的 DFT 标注。由于缺少端点能量，不能从图中的能量升高值直接计算 DFT 活化能垒。

## First project · 第一个项目

Follow the [Linux or WSL2 installation guide](INSTALL.md) to build the bundled TurboMACE 0.1.1 inference core. Supply a trusted model trained for the elements in your system. Weights and the native D3 parameter table are external. If your model requires CC-D3, set `CATPIPE_D3_TABLE` as described in the guide.

按 [Linux 或 WSL2 安装指南](INSTALL.md)编译内置的 TurboMACE 0.1.1 推理核心。请自行提供可信且覆盖体系元素的模型。模型权重和原生 D3 参数表需另行准备。若训练参考要求补加 CC-D3，请按指南设置 `CATPIPE_D3_TABLE`。

Run from a working directory containing your own `model.tmace` for Fe, C and O. The [example slab](src/catpipe_app/data/Fe_bcc_100_2x2.vasp) is an unrelaxed 2×2 bcc Fe(100) surface with 24 atoms in six layers, a lattice parameter of 2.87 Å and 10 Å of vacuum on each side.

在存有自备 Fe、C、O 模型 `model.tmace` 的工作目录中运行。[示例表面](src/catpipe_app/data/Fe_bcc_100_2x2.vasp)是未经弛豫的 2×2 bcc Fe(100)，共 6 层、24 个原子，晶格常数为 2.87 Å，两侧真空各 10 Å。

```bash
catpipe init demo --template co --example-surface --model model.tmace
catpipe check -c demo/catpipe.toml
catpipe check -c demo/catpipe.toml --single-point
catpipe run -c demo/catpipe.toml
catpipe status -c demo/catpipe.toml
```

| Task · 任务 | Command or option · 命令或选项 |
|---|---|
| Open the GUI or menu · 打开图形工作台或菜单 | `catpipe gui` / `catpipe menu` |
| Use your slab in place of the example · 替换示例表面 | `--surface surface.vasp` |
| Select the 131-reaction template · 使用 131 条反应模板 | `--template network-131` |
| Resume with unchanged inputs · 保持输入一致并续算 | `catpipe resume -c demo/catpipe.toml` |

## Search and verification · 搜索与验证

1. Relax the surface with the selected atoms fixed. Optionally generate single-carbon vacancies.<br>
   固定指定原子并弛豫表面，按需生成单碳空位。
2. Enumerate, optimize and identify adsorbates. Reuse shared species across the network.<br>
   枚举、优化并识别吸附物，在反应网络中复用相同物种的结果。
3. Screen by reaction energy and pair endpoints for dissociation, transfer or diffusion.<br>
   按反应能筛选任务，为解离、转移或扩散反应配对初末态。
4. Search with CI-NEB and Dimer, check vibrational modes and follow both downhill directions. Report whether the frequency check covered local atoms or all active degrees of freedom.<br>
   结合 CI-NEB 和 Dimer 搜索过渡态，检查振动模式并执行双向下坡。报告结果时请注明频率检查覆盖的是局部原子还是全部活动自由度。

For example, edit the existing `[search]` section to try up to 300 pairs per reaction and stop at three distinct Verified groups. The search can end earlier if no candidates remain.

例如，修改已有的 `[search]` 配置，让每条反应最多尝试 300 对构型，找到 3 个不同的 Verified 组后停止。候选耗尽时搜索会提前结束。

```toml
[search]
strategy = "adaptive"
max_pairs = 300
verified_target = 3
```

## Backends · 计算后端

| Backend · 后端 | Model and settings · 模型与设置 |
|---|---|
| [HPNN / HPNN2](docs/HPNN2.md) | HPNN is the default for `.pth`. Select HPNN2 for compatible CUDA radial splines. · `.pth` 默认使用 HPNN，兼容模型可选 HPNN2 径向样条。 |
| [TurboMACE](docs/BACKENDS.md) | Use an exported `.tmace` model with the bundled core. · 使用已导出的 `.tmace` 模型和内置推理核心。 |
| [EquiformerV2](docs/BACKENDS.md#eqv2) | Set `backend = "eqv2"` and `dispersion = "none"` for supported FAIR-Chem checkpoints. · 支持的 FAIR-Chem 检查点需显式指定后端并关闭外加色散。 |
| [DPA3](docs/DPA3.md) | Experimental FT2DP and DPA-3.1-3M inference. Set `backend = "dpa3"`, `dispersion = "none"` and select `dpa3_head`. · 实验性推理，按检查点选择任务头。 |

## Guides and upgrades · 使用与升级

- [GUI · 图形工作台](docs/GUI.md) · [Multiple surfaces · 多表面计算](docs/SURFACE_CAMPAIGN.md) · [GPU tuning · GPU 调参](docs/GPU_TUNING.md) · [Network tools · 网络分析](TOOLS.md)
- [Cluster searches · 团簇搜索](docs/CLUSTER_REACTIONS.md) · [Group transfer · 基团转移](docs/GROUP_TRANSFER.md) · [OC20 adsorbates · OC20 吸附物](docs/OC20_ADS.md) · [Collapse detection · 结构塌缩检测](docs/FS_GUARD.md)
- [v0.8.2 upgrade notes · 升级说明](docs/RELEASE-0.8.2.md) — Recompute affected pre-0.8.2 CC-D3 results in a fresh directory. For oblique ARC cells read before v0.8.1, check the third lattice vector and regenerate affected endpoints.<br>
  请在新目录复算受旧版 CC-D3 影响的结果。对 v0.8.1 之前读入的斜晶胞 ARC，请检查第三个晶格矢量，必要时重新生成端点。

## Citation and licensing · 引用与许可

**Huabo Zhao** · [CITATION.cff](CITATION.cff) · [Apache-2.0](LICENSE) · [NOTICE](NOTICE) · [Third-party notices · 第三方声明](THIRD_PARTY_NOTICES.md)

Please cite the software, models, methods and datasets you use. The original CatPipe CUDA code is Apache-2.0. The bundled TurboMACE and LASP-D3 components retain their MIT licenses. See the [OC20NEB data provenance](benchmarks/oc20neb/README.md#data-provenance) for attribution and modifications.

请引用实际使用的软件、模型、方法和数据集。CatPipe CUDA 原创代码采用 Apache-2.0，内置 TurboMACE 和 LASP-D3 组件保留各自的 MIT 许可。案例数据来源及修改见 [OC20NEB 数据说明](benchmarks/oc20neb/README.md#data-provenance)。
