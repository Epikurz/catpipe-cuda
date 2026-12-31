# CatPipe CUDA v0.8.4

## English

- **Bug fixes.** Adsorption, dissociation and transfer now track reactive atoms by index through sorting, deduplication and checkpoint loading. A lattice carbon and a reacting carbon can coexist. Diffusion segments distinguish moving atoms from spectators. This release also fixes the bundled TurboMACE D3 import.
- **Slabs containing C, N, O or H.** Surface detection checks whether these atoms are accessible to the incoming adsorbate. The potential must support all elements in the system.
- **Rolling-sphere surface detection.** A periodic rolling probe replaces the alpha-shape method by default for initial adsorption, dissociation products and transfer. Carbon vacancy enumeration still uses the alpha plateau to retain recessed lattice carbon.
- **GPU batch tuning.** With HPNN2, set `batch_size = "auto"` under `[calculator]`. On startup and resume, CatPipe benchmarks the current GPU and selects separate batch sizes for the active stages, including IS, FS, NEB, Dimer and frequency calculations. The memory reserve target is 20%. The report is saved to `autotune.json`. On CUDA out-of-memory errors, supported solvers retry with smaller batches and remember the reduced limits for the current engine.

Start a new output directory when upgrading from an older checkpoint or changing the surface method. For external POSCAR or ARC structures, provide reactive atom indices explicitly because these formats do not preserve ASE ownership tags.

## 中文

- **修复原子识别和配对错误。** 吸附、解离和转移过程中，程序按原子索引追踪反应原子，排序、去重和读取检查点后仍能区分晶格碳与反应碳。修复 CC → C + C 的产物计数、多峰扩散子段中移动原子与旁观原子的归属，以及内置 TurboMACE 的 D3 模块导入问题。
- **适用于含 C、N、O、H 的 slab。** 表面识别增加这些元素作为锚点时的可及性检查。势模型仍需覆盖体系中的全部元素。
- **改进表面识别算法。** 初始吸附、解离产物生成和转移默认用周期滚动球替代 Alpha Shape。碳空位枚举保留 alpha 平台法，以覆盖位置较深的晶格碳。
- **根据 GPU 实测自动调节批量。** HPNN2 项目在 `[calculator]` 中设置 `batch_size = "auto"` 后，启动及续算时会在当前 GPU 上实测，分别选择 IS、FS、NEB、Dimer 和频率计算等阶段的批量。目标显存余量为 20%，结果写入 `autotune.json`。支持降批的求解器遇到 CUDA 显存不足时会减小批量重试，同一引擎后续计算沿用降批上限。

从旧版检查点升级或更换表面识别方法时，请使用新输出目录。外部 POSCAR 和普通 ARC 无法保存 ASE 原子归属标记，请显式提供反应原子编号。

[Surface detection · 表面识别](https://github.com/Epikurz/catpipe-cuda/blob/v0.8.4/docs/SURFACE_ALPHA.md) · [GPU tuning · GPU 调优](https://github.com/Epikurz/catpipe-cuda/blob/v0.8.4/docs/GPU_TUNING.md) · [14 OC20NEB examples · 14 个测试案例](https://github.com/Epikurz/catpipe-cuda/releases/download/v0.8.4/CatPipe-OC20NEB-v0.8.4.zip)
