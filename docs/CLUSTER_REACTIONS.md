# 团簇表面自动反应搜索（实验功能）

使用 catpipe cluster 为自由团簇或负载团簇生成吸附构型、筛选双原子解离端点并验证过渡态。


## 已实现的实验入口

使用 `catpipe cluster` 单独运行。安装包含 ASE、SciPy 和 NetworkX 的 arc 可选依赖。默认读取第一帧，输入可用 XYZ、extxyz、VASP 或 DMol ARC。负载体系必须提供满秩晶胞，前两个晶格矢量的叉积指向载体上方。输出目录必须是新目录。

```bash
# 无模型预览自由团簇的 CO 构型
catpipe cluster --kind cluster --structure Fe55.xyz --species CO \
  --prepare-only --output preview

# 前 75 个原子为载体，其余为团簇
catpipe cluster --kind supported --structure particle.extxyz --support-count 75 \
  --model model.pth --species CH --max-per-type 2 --dissociate \
  --max-pairs 8 --neb-steps 100 --full-check --output ch_search
```

- 自由团簇使用非周期真空盒。负载团簇只在面内周期，支持用 `--cluster-indices 75-87,90` 指定从零开始的原子编号，区间包括两端。按近邻图展开跨胞团簇，拒绝断开的团簇或跨周期连成无限结构的输入。自由体系默认全动，负载体系默认固定载体高度范围底部 30%，保留已有 FixAtoms。`--fixed` 替换自动选择，`--fix-fraction 0` 关闭自动固定。
- 用 `--region cluster|interface|both` 选择起始位点。界面使用团簇和载体原子组成的桥位。顶位、桥位、三角空位由 alpha 形状及近邻筛选生成。按区域及类型分别设置 `--max-per-type`，零表示全部。`--rotations` 控制绕局部法向的取向数。弛豫后按实际接触重新分类，默认去掉只接触载体的端点，可用 `--allow-support` 保留。
- 模型运行先弛豫裸结构，再批量弛豫吸附物。默认止于吸附。双原子分子可用 `--dissociate` 分别移动两个原子之一，按母结构保留配对。每个原子尝试 `--neighbors` 个近邻落位。按质量加权位移从小到大排序，轮流从各初态取一对。`--max-pairs` 默认零，仅生成配对。设为正数时调用 CI-NEB、Dimer、局部频率和双下坡。
- 实验判据要求局部单虚频、键长与共价半径和之比在 0.85 到 1.8 之间、伸缩投影大于 0.5，含氢频率低于 −400 cm⁻¹，其他低于 −100 cm⁻¹。Verified 要求两侧收敛、低于鞍点且分别得到完整吸附物和两个仍吸附的原子。`--full-check` 追加全活动原子频率并使用该模式下坡。检查 `strict_verified` 判断全模式是否也通过。此为团簇专用实验判据。
- `summary.json` 记录原子编号、位点、筛选、配对与搜索结果。`pairs.extxyz` 每两帧为一对。`verified_K.extxyz` 按实际下坡 IS、TS、FS 排列，中间帧含 mode，三帧不构成完整 MEP。实际下坡能垒取 `searches[K].detail.verification.energies.barrier_eV`。命中数按配对统计，尚未做鞍点去重。
- 当前限 HPNN 系列 .pth，关闭 D3。假定单个连通团簇，团簇与载体通过编号追踪。暂未支持多原子解离、扩散、转移、手性与骨架精细判重、严格避障、界面自动分组及完整网络归档。超小或近共面团簇的采样有限。
