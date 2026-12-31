# CatPipe CUDA v0.8.2

## 升级提醒

- 修复 CC-D3 fast 和 reference 的配位数平滑偏差，周期坐标、配位数累加及 C₆ 插值使用双精度，统一单位换算。仍需通过 `CATPIPE_D3_TABLE` 提供匹配的外部参数表。
- 使用上述 D3 后端的项目会记录 `standard-cn-v1`。旧结果不会自动更新。建议在新目录复算依赖旧 D3 的能量、力和过渡态，避免混用修复前后的结果。
- 修复 HPNN 加载模型时可能缺少 torch-cluster 和 torch-scatter 算子注册的问题。

## 新功能

- [DPA3](DPA3.md) 实验后端支持 FT2DP 和 DPA-3.1-3M 多任务检查点、动态批处理与 CUDA SiLUT。显式指定 `backend = "dpa3"` 和 `dispersion = "none"`，按模型设置 `dpa3_head`。
- [团簇工作流](CLUSTER_REACTIONS.md) 提供自由团簇、负载团簇和界面位点预览。带模型的搜索限 HPNN 系列 .pth，解离入口限双原子分子。
- [EquiformerV2](BACKENDS.md) 按检查点选择 CUDA 布局，支持 FAIR-Chem 回退。新增 [OC20NEB 双后端算例](../benchmarks/oc20neb/README.md) 和 DFT 路径对照。

按[安装说明](../INSTALL.md)从源码构建。模型权重和 D3 参数表需另行提供。

## 发布验证

在 RTX 4060 Laptop、CUDA 12.8、Python 3.10 上运行测试，467 项通过，61 项跳过。测试包含 FT2DP 40w 模型的单帧与批量对比。部分依赖其他权重、参考实现或外部输入的测试未运行。

针对 FeCHO 的 PBE 零阻尼双体 D3，在 373 帧上比较 simple-dftd3 参考数据。fast 最大总能量差为 5.59×10⁻⁶ eV，最大力分量差为 8.41×10⁻⁶ eV/Å。reference 最大力分量差为 8.17×10⁻⁶ eV/Å。样本包括同一过渡态的差分位移，未覆盖变胞应力和其他阻尼。
