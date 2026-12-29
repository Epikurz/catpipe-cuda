# HPNN2 与原版 HPNN 共存

`hpnn2` 直接加载与原版相同的可信 TorchScript .pth 文件。它在加载时用 FP64 构建 2048 段 Hermite 插值表，在 CUDA 上用同一插值多项式求径向权重及导数。两个后端共用 CUDA 求力、D3 和搜索程序。表只属于当前模型实例。

## 选择方式

已有项目在 TOML 的 [calculator] 下设置以下参数。为新计算指定单独的 project.output。

```toml
[calculator]
backend = "hpnn2"
model = "model.pth"
device = "cuda:0"
batch_size = 8
dispersion = "d3"
d3_backend = "fast"
```

开启 D3 前请按照[安装说明](../INSTALL.md)准备外部参数表。

原项目省略 backend 或选 auto 时，.pth 仍走 hpnn。编号菜单选 22 → 09。图形工作台在计算设备中选计算后端。手动指定 D3 时请核对势函数的训练参考。

按安装说明安装当前版本后，执行以下命令。

```bash
catpipe check -c catpipe.toml --single-point
catpipe run -c catpipe.toml
```

单点、弛豫、频率、NEB、Auto-TS 和网络命令可使用 `--backend hpnn2`。Dimer、slow growth、增强采样和 minima hopping 使用 `--calculator-backend hpnn2`，避免与求解器开关冲突。

```python
from catpipe_engine import create_engine

original = create_engine("model.pth", backend="hpnn", d3=True)
optimized = create_engine("model.pth", backend="hpnn2", d3=True)
assert optimized.radial_backend == "spline"
```

## 兼容性与复现

- 需要 CUDA、FP32、SphConv3、Guass_Basis、CosineCutoff 和 Linear–SiLU–Linear 径向网络。模型不兼容或显式要求其他径向实现时会报错。原版 hpnn 保留已有的径向选择逻辑。
- hpnn2 写入独立的运行签名。同一个模型切换后端时用新目录。原版的历史签名保持兼容。回放新 hpnn2 配对归档并提供 .pth 时默认沿用 hpnn2，可显式传入 `--backend hpnn` 做交叉回放。
- 初次使用其他权重时建议在同一批几何上核对能量、力和频率。表面位点生成、收敛和提前停止均可能放大微小数值差异。独立搜索时还应核对候选数及实际路径。
