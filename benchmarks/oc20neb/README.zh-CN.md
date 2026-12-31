# OC20NEB 双后端测试案例

**CatPipe CUDA v0.8.4** · [English](README.md) · [案例清单](cases.json) · [参考结果](reference.csv)

本包包含 14 个案例。每个案例都从裸表面和反应式出发，生成吸附构型、配对初末态，再用 CI-NEB 和 Dimer 搜索过渡态。搜索时不读取 DFT 初末态、过渡态或能量标签。

## 1. 检查输入

进入独立案例包的解压目录，或源码中的 `benchmarks/oc20neb`。以下命令适用于 Python 3.10 及以上版本。安装依赖后，检查和预览均可离线运行，无需 GPU。

```bash
python -m pip install ase 'tomli>=2; python_version < "3.11"'
python test_inputs.py
python run.py eqv2 --case 9943_100-1 --prepare-only --out runs/preview
```

检查脚本为两个后端各生成 14 套临时输入，检查固定原子、计算设置、反应条目及参考表。预览命令会保留 CH → C + H 的输入，可在 `runs/preview/eqv2/9943_100-1/` 查看。已存在的案例目录不会被覆盖，重复运行请换用新的 `--out`。

## 2. 准备模型并运行

按[安装指南](https://github.com/Epikurz/catpipe-cuda/blob/v0.8.4/INSTALL.md)准备 GPU 环境。模型权重需另行取得。下载前请阅读[来源、校验方式和使用条款](README.md#setup-and-weights)，尤其注意 MatPES-PBE 的学术非商业使用限制。下列命令均在案例包目录执行。

### TurboMACE + MatPES-PBE

执行 `bash models.sh turbomace` 获取并校验原始模型，按[导出步骤](README.md#turbomace)在独立环境将模型转换为 `.tmace`。切回 CatPipe 环境后执行以下命令。

```bash
python run.py turbomace --case 9943_100-1 --out runs/smoke
```

### EquiformerV2

按[后端指南](https://github.com/Epikurz/catpipe-cuda/blob/v0.8.4/docs/BACKENDS.md#eqv2)在 CatPipe 源码根目录准备 `overlay` 和 `extra`。把下面的路径改为该源码根目录。只对 EquiformerV2 进程设置这些依赖。

```bash
bash models.sh eqv2
CC_ROOT=/path/to/catpipe-cuda
PYTHONPATH="$CC_ROOT/overlay:$CC_ROOT/extra" python run.py eqv2 --case 9943_100-1 --out runs/smoke
```

可用 `--model FILE` 指定已有权重。两种后端请依次运行。省略 `--case` 默认运行 6 个对照案例，换成 `--set extra` 运行 8 个扩展案例，换成 `--set all` 运行全部 14 个。

## 3. 核对结果

- 在 `<输出目录>/<后端>/summary.csv` 检查状态、尝试次数、虚频和 Dimer 最大力。单例日志位于对应案例目录的 `console.log`。使用 `--require-verified` 可让未验证的搜索返回非零退出码。
- 每个案例最多尝试 12 对构型，目标是 1 组 Verified。此处 Verified 表示通过模型下的局部振动检查，双向下坡连接目标物种。还需单独核对吸附位点、鞍点和能垒是否与 DFT 一致。Good 状态尚未确认下坡连通性。
- [历史搜索记录](reference.csv)共 20 条。6 个对照案例按既往 EquiformerV2 搜索成功的结果选取，另 8 个仅提供 MatPES-PBE 搜索记录。请勿据此推算全数据集成功率。
- [固定路径对照](profiles.png)包含 14 条路径、每条 8 个中间图。各曲线以自身第一个中间图为零点。端点缺少能量标注，因此图中升高值不能作为 DFT 活化能垒。复算需要[另行下载原始轨迹](README.md#optional-fixed-path-evaluation)。

数据来自 Wander 等发布的 OC20NEB（CC BY 4.0）。本包从首帧移除吸附物，保留晶胞度量、原子顺序与固定层，调整晶胞方向和表面位置，再转换为 VASP 格式并映射反应物种。请保留[出处与修改说明](README.md#data-provenance)及 [NOTICE](NOTICE)。
