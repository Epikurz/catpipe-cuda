# CatPipe CUDA

**Huabo Zhao** · 0.8.2 · [Apache-2.0](LICENSE) · [第三方声明](THIRD_PARTY_NOTICES.md)

## [v0.8.2 更新与升级说明](docs/RELEASE-0.8.2.md)

修复 Fast-D3 与 HPNN 算子注册，新增 [DPA3](docs/DPA3.md) 和 [团簇反应搜索](docs/CLUSTER_REACTIONS.md) 实验入口。旧版 D3 结果建议在新目录复算。

CatPipe CUDA 在 GPU 上批量计算表面吸附和反应网络。HPNN 和 TurboMACE 可通过命令行、编号菜单或本地图形工作台使用。v0.8.0 新增实验性 [EquiformerV2 后端](docs/BACKENDS.md#eqv2)，通过 TOML 和 Python API 启用。

## [OC20NEB 双后端测试包](benchmarks/oc20neb/README.md)

从公开裸表面和反应式出发，在 **EquiformerV2** 与 **TurboMACE + MatPES-PBE** 上独立搜索。包含 6 个对照例和 8 个扩展示例、[权重下载与校验](benchmarks/oc20neb/README.md#setup-and-weights)、[实测结果](benchmarks/oc20neb/reference.csv)和[原始 DFT 路径对照图](benchmarks/oc20neb/profiles.png)。6 个对照例按已有 EquiformerV2 Verified 结果选取，不能据此推断整个数据集的命中率。公开轨迹的中间图有能量和力，本组端点缺少能量，图中相对能量不能直接当作 DFT 能垒。

## 0.8.1

- [OC20NEB 吸附物库](docs/OC20_ADS.md) 新增 25 个片段，H–H 键识别上限调整为 0.80 Å。

- 修复斜晶胞 ARC 回读时第三个晶格矢量的计算，保留倾斜真空方向及原子分数坐标。若旧结果受影响，请在新目录重新生成端点并搜索。
- [HPNN2](docs/HPNN2.md) 支持兼容的 .pth 模型使用 CUDA 径向样条插值。默认后端仍为 hpnn。
- [原子与基团转移](docs/GROUP_TRANSFER.md) 增加 C、OH、NH、NH2、CH3 和 CHO 的转移映射与验证。

## 计算流程

1. 固定指定原子，弛豫表面，按需生成单碳空位。
2. 枚举、优化和识别吸附物，复用同一反应网络中的物种结果。
3. 根据反应能筛选任务，为解离、转移与扩散反应生成末态并配对。
4. 组合 CI-NEB、Dimer 和有限差分频率分析搜索过渡态。启用双下坡后，检查两端物种并记录 Verified 结果。
5. 从归档分析反应路径和势能图。局部频率筛选与全自由度鞍点验证的含义不同，报告结果时请注明验证范围。

## 快速开始

按 [安装说明](INSTALL.md) 准备环境。安装时从随仓库提供的 TurboMACE 0.1.1 源码编译私有推理模块。无需另装 TurboMACE 或其 CUDA wheel。请自行提供适用的可信模型。仓库包含吸附物库、成键图、反应模板以及一个理想 bcc Fe(100) 2×2 示例。模型权重不随包提供。原生 D3 还需要外部参数表，具体选择应与模型的训练参考一致。

启动图形工作台或编号菜单。

```bash
catpipe gui
catpipe menu
```

命令行示例使用自备模型和内置的[理想铁表面](src/catpipe_app/data/Fe_bcc_100_2x2.vasp)。该结构由 ASE bcc100 生成，晶格常数 2.87 Å，共 6 层、24 个 Fe 原子，两侧真空各 10 Å，未经弛豫。请先验证模型覆盖 Fe、C、O。使用自己的表面时，将 `--example-surface` 换为 `--surface surface.vasp`。

```bash
catpipe init demo --template co --example-surface --model model.tmace
catpipe check -c demo/catpipe.toml
catpipe check -c demo/catpipe.toml --single-point
catpipe run -c demo/catpipe.toml
catpipe status -c demo/catpipe.toml
```

可用 `--template network-131` 选择 131 条反应。按体系修改生成的 TOML，下面的设置表示每条反应最多搜索 300 对，目标为 3 个独立 Verified 过渡态。候选耗尽时可能提前结束。

```toml
[search]
strategy = "adaptive"
max_pairs = 300
verified_target = 3
```

断点续算使用 `catpipe resume -c demo/catpipe.toml`。请保持模型、结构和配置与原任务一致。运行项目和模型建议存储在仓库外。

## 使用指南

- [后端选择、模型格式和色散](docs/BACKENDS.md)
- [图形工作台](docs/GUI.md)
- [多表面计算](docs/SURFACE_CAMPAIGN.md)
- [TurboMACE 自动调参](docs/GPU_TUNING.md)
- [反应枚举、拆分和路径分析](TOOLS.md)

## 作者、引用与许可

作者为 Huabo Zhao。使用本软件发表研究时，欢迎引用 [CITATION.cff](CITATION.cff)，并根据实际使用的方法引用模型、算法与第三方软件。

CatPipe CUDA 原创部分采用 [Apache License 2.0](LICENSE)。内置 TurboMACE 推理核心与 LASP-D3 衍生组件保留各自的 MIT 许可。详见 [NOTICE](NOTICE) 和 [第三方声明](THIRD_PARTY_NOTICES.md)。模型、原生 D3 参数表与用户输入的授权由各自提供者决定。

## 0.8.0

新增 EquiformerV2 OC20 31M All+MD 固定晶胞推理，支持批量弛豫、CI-NEB、Dimer、有限差分频率、Auto-TS 和双下坡。请显式设置 `backend = "eqv2"` 和 `dispersion = "none"`。模型和 FAIR-Chem 需另行准备。详见[安装与配置](docs/BACKENDS.md#eqv2)。

## 0.7.1

TurboMACE 解离终态筛选支持[单帧异常隔离和原子塌缩检测](docs/FS_GUARD.md)。
