# SurfaceCampaign 多表面批量计算

对一组基底运行同一个 CC 项目的任务，或临时指定只算吸附的物种。每个面有独立输出和检查点。一个进程按清单顺序运行，复用已加载的模型。多面入口不改变单面项目的运行规则。

## 从界面开始

- 编号菜单 **29** 可新建、打开清单或查询状态。选择保存好的 TOML、表面目录和输出目录。默认固定方式和比例直接回车即可。可输入序号修改单面规则，输入负序号移除表面。预览后保存 JSON 并选择运行阶段，按序号指定子集。
- GUI **多表面** 可用当前已保存项目或指定 TOML，扫描目录或逐个添加文件。修改全局规则后，使用「跟随全局」的行会同步应用。点击「预览固定原子」，展开各行查看路径和固定编号。保存清单后勾选表面运行，打开「刷新分面状态」查看结果和分面日志。勾选只影响本次运行。更改清单时另存新文件。
- 仅吸附物种填 `CO H O` 时，无需虚构反应。留空则沿用项目的吸附与反应计划。同一面内物种只准备一次。

## 清单与固定规则

从[示例清单](../examples/surfaces.json)开始。相对路径基于清单目录，表面文件相对于 surfaces_dir，TOML 内部路径仍相对于 TOML。适用 VASP、POSCAR、CONTCAR、ARC 和周期 XYZ/extxyz，多帧只读取第一帧。目录扫描仅查当前层。表面名称必须唯一。同一材料的不同缺陷面需要分别列出。

- `project` 指向公共 CC 项目 TOML，沿用势、D3、吸附区域、优化条件和反应 JSON。清单替代其中的单面结构和固定设置。旧版 LASP 的 config.json、nodefile 和执行器不参与运行。
- `workpath` 是多表面专用结果目录，默认 surface-runs，首次运行使用新目录或空目录。
- `adsorption_only` 可选，例为 `["CO","H","O"]`。指定后替换任务列表。混合任务请在公共反应 JSON 中同时写 adsorption 和 dissociate 等字段。
- 默认 `fix_mode="percent"`、`fixbelow=0.30`。基底原子按 z 稳定排序，固定最低的 max(1, round(N × 0.30)) 个，包含晶格碳。仅输入基底，勿将后加吸附物混入基底。若同层被截断，预览会提醒。保留 VASP 等输入中的 FixAtoms，实际固定数可高于自动选中数。
- `relative` 取 z − z_min ≤ fixbelow 的原子，`absolute` 取 z ≤ fixbelow 的原子，高度单位 Å。`off` 关闭自动固定。单面条目可覆盖全局规则。默认比例与自定义比例范围为 0 到 1 之间，不含端点。预览编号从零起，均为输入顺序。固定集合在基底上解析一次，表面排序和删碳后映射，再由单面网络继续复用。
- 已指定模型及表面的项目无需修改。预览不加载模型，执行前请确认清单中的 TOML 引用可信模型。

## 命令行

```bash
catpipe surfaces surfaces.json
catpipe surfaces surfaces.json --stage prepare
catpipe surfaces surfaces.json --stage search --resume
catpipe surfaces surfaces.json --stage search --resume --surface Fe100
catpipe surfaces surfaces.json --stage analyze
```

默认 preview 只检查输入。prepare 计算基底和共享物种，filter 增加反应能筛选，search 包含完整搜索，analyze 用已有结果重建汇总。可跳过分阶段运行，直接 search。首次运行无需 --resume。已有目录用 --resume，可同时加入新面。只对已完成物种和反应复用检查点，未完成的计算从对应任务重新开始。

同一面可追加反应或物种，已完成任务、准备条件、模型、基底和物种库必须兼容。若新扩散任务要求将已有物种的枚举区域由 auto 切换到 full，请使用新目录。仅吸附转反应时须保留原有物种，额外物种可写入反应 JSON 的 adsorption 数组。改变了固定集合、删减任务或更换模型时选新目录。

分卡时用独立进程分别指定不重叠的 --surface 子集。每个进程设置 CUDA_VISIBLE_DEVICES 并在 TOML 中使用 cuda:0。按表面加锁，汇总短时串行。当前采用 Linux/WSL 文件锁，未提供自动 GPU 分配。单面失败会记录原因并继续其他面，进程以非零状态退出。

## 结果

- campaign_status.json 保存逐面状态、结构哈希、预览固定编号、截断提示和阶段。done 表示阶段已完成，具体反应可能被筛除或没有命中。
- adsorption.csv 保存各面每个物种的优化总能。比较吸附能前仍需扣除该面基底与一致的吸附物参考能。
- reactions.csv 汇总每面每条反应的状态、不同 Verified 数和最低 TS 总能。普通解离的 reference_barrier_eV 取最低 Verified TS 减去最低识别 IS。无有效 TS 时留空。
- 每面目录沿用单面 pipeline.log、summary.json、surface、species、各反应结构、results 和 catpipe.db。选择子集重跑时，汇总保留其他面。输入顺序与重排后的编号对照见 surface/status.json 的 new_to_input。
