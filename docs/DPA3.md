# DPA3 实验后端

已测试 FT2DP-v2.2-100w-m3.pt 和 FT2DP-v2.2-40w-m3.pt。两者均为 DeepMD PyTorch 多任务检查点，默认选择 FT2DP 头。Python 可显式传 head="MatPES" 或 head="OC22"，三个头均已做能量和力对照，过渡态续算使用 FT2DP。不同头的绝对能量不能直接混用。仅加载可信检查点。

## 从源码运行

默认使用独立实现，直接读取 .pt，运行时无需安装 DeepMD。测试环境为 cc-gpu、PyTorch 2.9.1 cu128、Python 3.10 和系统 CUDA 12.8 nvcc。进入本仓库根目录，按实际位置调整模型和编译器路径。

```bash
conda activate catpipe
export PATH=/usr/local/cuda-12.8/bin:$PATH
export PYTHONPATH="$PWD/src"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python - <<'PY'
from ase.io import read
from catpipe_engine import create_engine
e = create_engine("../FT2DP-v2.2-100w-m3.pt", backend="dpa3", batch_size=2, d3=False)
a = read("src/catpipe_app/data/Fe_bcc_100_2x2.vasp")
print(e.fused_layers, e.calculate(a).energy)
b = a.copy()
b.positions[-1, 0] += 0.05
for result in e.calculate_batch([a, b]):
    print(result.energy, result.forces.shape)
PY
python benchmarks/dpa3_compare.py src/catpipe_app/data/Fe_bcc_100_2x2.vasp ../FT2DP*.pt
```

已有项目可替换对应配置。由于多个后端使用 .pt，必须显式指定 dpa3。

```toml
[calculator]
backend = "dpa3"
model = "../FT2DP-v2.2-100w-m3.pt"
device = "cuda:0"
batch_size = 2
dispersion = "none"
```

## 能力与限制

- 模型驻留 GPU。相邻、等原子数且周期类型一致的结构可以合批。auto 在此后端固定取 2，建议先试 1 或 2，再按显存调整。仅支持三维周期或完全孤立结构。固定晶胞，不提供应力与额外 D3。
- CUDA SiLUT 在一次启动中计算 FP32 激活及其一阶导数，供力反传使用。首次调用编译并缓存。Python 传 fused=False 可关闭融合。邻居、环境矩阵、稀疏有序角对、RepFlow、任务头和坐标梯度均由 CC 使用 PyTorch 实现。支持力的有限差分频率，禁止用于训练或二阶自动微分。
- 已实测单点、批量、固定原子弛豫、局部频率、Dimer 和双下坡。NEB 做了短步测试。GUI、编号菜单、完整反应网络与通用安装包尚未验证。团簇建模等流程可能需要另外安装 alphashape、trimesh 等依赖。

## 公开预训练 DPA-3.1-3M

从 [DeepModeling 官方模型仓库](https://huggingface.co/deepmodelingcommunity/DPA-3.1-3M) 获取 DPA-3.1-3M.pt。SHA256 为 `86dd3a804d78ca5d203ebf98747e8f16dff9713ba8950097ceb760b161e19907`。该检查点含 31 个任务头，无 FT2DP 头。必须显式选择任务头。修改现有项目对应字段即可。

```toml
[calculator]
backend = "dpa3"
model = "../DPA-3.1-3M.pt"
dpa3_head = "OC20M"
batch_size = 2
dispersion = "none"
```

Python 使用 `create_engine(path, backend="dpa3", head="OC20M", batch_size=2)`。基准脚本使用 `--head OC20M`。测试环境变量为 `CC_DPA3_HEAD=OC20M` 和 `CC_DPA3_MODEL`。不同头使用独立输出目录。新 DPA3 任务签名包含任务头，缺失此字段的旧任务无法直接续算。

OC20M 和 OC22 各验证 6 帧，分别为 Fe(100) 2×2 吸附 CO、Fe5C2(021)、Fe55 上的 CO 解离构型及其扰动。相对 DeepMD，最大总能量差 3.11e-6 eV，最大力分量差 2.15e-6 eV/Å。其余 29 个头未验证。

## 独立实现验证

适配上述两个 FT2DP v2.2 与公开 DPA-3.1-3M 动态 RepFlow 检查点。使用 torch.load(weights_only=True) 读取选定任务头。仅保留当前头的模型权重。对小周期晶胞依据倒格矢长度生成多重镜像，保留周期自身镜像。角度图含同一邻居配对。最后一层仅更新能量所需的节点。邻居构建仍需按原子和镜像数计算距离，大体系和极端斜胞要关注显存。

如需官方对照，可在另一个安装 DeepMD 的环境中传 implementation="deepmd", fused=False，或给上述脚本加 --official。默认脚本比较独立实现的 PyTorch 激活与 CUDA 激活。可设置 CC_DPA3_MODEL 指向检查点并运行 python -m pytest -q tests/test_dpa3.py。

官方对照采用 DeepMD-kit 3.2.0、PyTorch 2.12 cu129。两个模型各测试 16 帧，FT2DP 头使用 Fe55 + CO、Fe5C2(021)、斜胞 FeCH、孤立 CO 及其扰动，另外两个头使用后两种体系及其扰动。32 帧中总能量差最大 3.011e-6 eV，力分量差最大 2.385e-6 eV/Å。软件一致性不代表模型的物理精度。

独立版在 Fe5C2(021) 固定前 10 个原子弛豫 5 步收敛，固定原子位移为零。100w 在 Fe55 团簇上续算 CO 解离，Dimer 51 步耗时 38.26 秒，最大力 0.01849 eV/Å。CO 局部虚频 −593.775 cm⁻¹。双下坡两端均收敛，C–O 为 1.170 和 3.300 Å，按物种验证通过，正向能垒 1.596246 eV，反应能 −0.315230 eV。未指定参考端点做几何匹配。

## 独立版性能

RTX 4060 Laptop，Fe55 + CO 共 57 个原子，三维周期大盒。模型预热后测 5 次取中位数。峰值取 PyTorch 分配量。

|检查点|单帧 (ms)|4 帧整批 (ms)|4 帧折合每帧 (ms)|4 帧峰值 (MB)|
|---|---:|---:|---:|---:|
|100w|174.76|181.55|45.39|1283|
|40w|181.52|173.17|43.29|1283|

历史数据与本次的 PyTorch 版本不同，短时计时有波动。

## 首版 DeepMD 适配器基准（历史数据）

RTX 4060 Laptop，57 原子 Fe55 + CO，三维周期大盒。模型预热后测 5 次，列出中位数。参考和融合共用 CC 适配器。显存取 PyTorch 峰值分配量，单位为十进制 MB。

|检查点|单帧参考 → 融合 (ms)|4 帧整批参考 → 融合 (ms)|4 帧峰值参考 → 融合 (MB)|
|---|---:|---:|---:|
|100w|240.63 → 179.26|225.98 → 180.40|2316 → 1569|
|40w|212.71 → 175.87|212.43 → 184.25|2333 → 1586|

批大小 1、2、4 中总能量与力分量的最大绝对差分别小于 1.31e-6 eV 和 8.05e-7 eV/Å。这只检验实现一致性。基准脚本读取输入第一帧，复测时需提供相同构型和周期设置。

在已有 Fe55 上 CO 解离鞍点附近用 100w 续算，Dimer 51 步收敛。仅对 C、O 做有限差分，得到一个 −594 cm⁻¹ 虚频。双下坡按键图验证为 CO 和 C + O，正向能垒 1.596 eV。没有指定参考端点匹配，也没有做独立盲搜或全原子鞍点验证。
