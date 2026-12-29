# CC 离线工具

安装项目 `python -m pip install '.[arc]'` 后使用 `cc-tools`。也可直接在项目根目录用 `PYTHONPATH=src python -m catpipe_tools` 替代命令名，工具只需 Python 3.10+、ASE 和 NetworkX。计算引擎不会调用工具，工具不会启动 GPU、加载势函数或导入 CatPipe。所有输出请指定新文件或新目录。

## 编号菜单中的离线工具

在终端启动 `catpipe`。23–25 无需启动 GPU。可以先用 02 打开项目，也可以在子菜单中给出文件或目录。所有输出请指定新目录。

### 23 拆分与多卡准备

- **01 只拆 JSON**。选择 reactions.json 和最少分片数，输出 reactions_001.json 等文件。保持同一初态分开，实际文件数可能更高。
- **02 生成并行项目**。选择已保存的 TOML，输入可见 GPU 编号，例如 `0,1,2,3`。每片有自己的 catpipe.toml、reactions.json 和 run 目录，表面与 PTH 使用绝对路径引用。按分配的反应数选择下一张卡。拆分先检查反应名是否完整且不跨片重复。
- 在目标机器核对模型、表面路径和设备映射。若已设置 CUDA_VISIBLE_DEVICES，请输入进程看到的逻辑编号。菜单只生成脚本。确认没有同目录的在运行任务后，在激活的 CC 环境执行 `bash parallel/run_all.sh`。跨卡并行，同卡按顺序处理，每片按是否存在签名自动选择 run 或 resume。查看各片的 run.log、resume.log 和 run/pipeline.log。任一分片命令失败时脚本返回非零。
- 131 模板分给 4 张卡会生成 5 份，分别是 27、26、26、26、26 条。初态互斥约束可能使各卡负载不均，反应数相近也不保证用时相同。

### 24 OneClick

输入一个网络 run 目录，或输入含 shards.json 的并行根目录（例如 parallel）。还可逐行输入多个反应互不重叠的 run，空行结束。多卡根目录要求每片已产生 summary.json。选择 TS 等级，决定是否生成 ASE structures.db。默认输出 analysis/index.html、reaction_graph.json、reaction_results.csv 等，以及六组默认路径查询。计算仍在进行时只代表当前快照。请勿将原任务和同反应补算目录作为不重叠分片合并。

### 25 指定产物的 PES

在 GUI 的「PES 与分析」选项卡中选择含有 summary.json 的 run 目录。可从当前项目带入路径。每行写一组查询，如 `CO+H=CH+O`、`CO+4H=CH4+O`。选择等级和步数后点击「分析并绘图」。示例按钮只填写查询，不会导入历史结果。留空可只看逐步能垒与统计。可切换同一进料下的候选路径，能量轴共用同一范围。选择「导出 SVG」或「导出 PNG」保存当前图。统计取自当前检查点，任务仍在运行时可再次点击分析刷新。单吸附按物种计一次，共吸附累计解离末态和转移两端。各任务分别去重，弛豫收敛不等同于振动稳定。

在「网络工具」中也可以读取 OneClick 的已有报告。绿色横线代表中间态，橙色横线代表过渡态，虚线只连接驻点。长路径可以横向滚动。每张图以该查询的进料为零点，采用报告中记录的 TS 等级和网络参考能。

01 复用 24 的分析目录和原 TS 等级。02 直接从 run 或并行根目录分析，可重新选等级。分别输入进料与目标产物，例如下表。物种名称须与网络一致，前置整数表示个数。H2 与 2H 的含义不同。

| 进料 | 目标产物 | 说明 |
|---|---|---|
| O+2H | H2O | 允许多步生成水 |
| CO+4H | CH4 | 允许终态保留 O 等其他物种 |
| CO+6H | CH4+H2O | 要求两种产物同时存在 |

默认最多 8 步、5000 个搜索状态。输出目录包含 index.html、pathways.json、pes.csv。按相对进料最高点列出最多三条候选路径，逐步能垒见 barrier_eV。能量包含旁观物种的参考贡献。路径来自已有 TS 的网络搜索，未进行新 NEB 或动力学计算。若未找到，检查进料计量、TS 等级、可用单步和深度。truncated 表示状态上限影响了搜索。

## 拆分计算计划

```bash
cc-tools split src/catpipe_app/data/network-131.json -o plans
```

输出 reactions_001.json 等可独立提交的计划。以反应物的无序多重集为 IS，解离和扩散共用单物种键，转移使用完整双物种键。CO + CO 保留两个 CO。相同 IS 必须放在不同文件，按文件当前任务数均衡分配。默认取可行的最少文件数，`-n 8` 指定至少 8 份。021 基准最少 5 份，各含 27、26、26、26、26 条。原计划的全局设置、逐反应覆盖项和 adsorption 项随文件保留。不同分片的独立计算仍可能重复优化同一物种。旧式 reactions 字段只支持由 is_name、fs_name1、fs_name2 定义的解离列表。

## 从结构库穷举

```bash
cc-tools generate -o all_reactions.json
cc-tools generate --types dissociate --include-mappings -o cuts.json
cc-tools generate --types transfer --elements O --species C CO CO2 -o co_transfer.json
cc-tools generate --ads ads.json --ads-graph ads_graph.json --types dissociate diffuse \
  --template src/catpipe_app/data/network-131.json -o selected.json
```

默认读取项目内置的两份 JSON。模板只继承计算参数，重新生成反应范围。指定自建库仅用于离线枚举，交给 CC 计算前应确认物种和结构图与引擎数据一致。

- 解离算法和独立拼接验证来自 catpipe_dev 的 reactions.py 及其测试，已移植到本项目。按元素标记的连通简单图逐一删除桥边，两个片段都要与物种库完整同构。保留相同产物和异构物种。默认每条关系仅一次，`--include-mappings` 额外写出断键和片段映射，零基下标对应 ads_graph 的节点顺序。
- H/O 转移由 A → A′ + X 与 B′ → B + X 两条解离组合成 A + B → A′ + B′。排除反应前后物种组合相同的交换。默认每对互逆转移只取一个确定方向，`--both-directions` 同时生成逆向。自由 X 可以作为推导中间物种，无需列入 --species。扩散默认每种物种一条。
- 当前 ads 中 73 个物种，结构图 71 个。只有坐标的 CCH 和 CO_tilt 会显示在 missing_graph。默认共生成 190 条解离、3321 条 H 转移、325 条 O 转移和 71 条扩散。它们是图模型候选，未检验表面稳定性和 TS。模型不覆盖键级变化、开环后仍连通的反应或多键协同断裂。

## 一键分析

```bash
cc-tools oneclick project/run -o analysis
cc-tools oneclick run_001 run_002 run_003 run_004 run_005 -o combined
cc-tools oneclick project/run --quality good -o good_view \
  --route 'CHCO=CCO+H' --route 'CO+CO=CO2+C' --route 'OH+OH=H2O+O'
```

输入为 CC 网络目录，可在运行时读取。只读取 summary.json 快照中完成的反应，未完成任务保留状态。可一次给出多个反应不重叠的分片。程序检查表面、固定方案、模型、D3 和物种库签名，裸板能量相差超过 0.001 eV 时拒绝合并。重复出现的单物种及共吸附组合取最低能。旧 LASP 工作目录和逐反应队列不是这里的输入格式。

打开 index.html 查看可点击的物种邻接关系、筛选反应表及路径能量图。network.graphml 使用物种和反应两类节点，边属性 stoichiometry 保存计量数。reaction_graph.json 保存反应两侧、能量和计算状态。structures.db 为 ASE 数据库，可用 `ase db analysis/structures.db` 查看，用 `--no-db` 跳过。归档保留输入路径和帧号，振动文件仍在原计算目录。

| 文件 | 内容 |
|---|---|
| reaction_results.csv、transfer_results.csv、migration_summary.csv | 状态、最低 Good 与 Verified、参考能垒、双下山局部能垒和迁移能垒 |
| species.csv、coadsorption.csv | 单物种和共吸附最低能、共吸附能相对独立参考的偏移 |
| water_formation_reactions.csv | 含水产物的正向和反向反应 |
| ts_inventory.csv | 命中记录、指纹组、子段、虚频、最大力、结构路径 |
| pathways.json、pes.csv、result_overview.md | 路径、逐步能量与搜索报告 |
| reactions.json、energy_database.json | 分析范围与总能数据，barrier 字段存 TS 绝对能量 |
| analysis_manifest.json、result_audit.json | 数据来源、快照哈希、搜索设置、缺失归档和能量异常 |

默认使用完整单步中绝对能量最低的 Verified，`--quality good` 可放宽到 Good。`--quality strict_verified` 仅选有全部可动原子单虚频、全模式化学判据及双下坡证据的结果，旧记录不自动升级。多峰子段仅进入清单。能量单位为 eV。双物种优先用对应共吸附的最低能，缺失时用 E(A) + E(B) − E(裸板)，并标记 independent。局部能垒独立取自所选 TS 的双下山端点。缺失 TS 的反应不参与路径搜索，空白不表示零。

路径搜索保留物种计量数，双向展开解离和转移。目标为指定产物多重集全部出现，允许保留旁观物种。每个查询最多给出三条路径，按相对进料的最高 TS 排序。超过两物种时采用独立吸附参考，TS 加上剩余旁观物种的相对能量。能垒低于 −0.001 eV 的步骤不参与搜索。默认深度 8、队列和展开上限各 5000，可用 `--depth` 和 `--max-states` 调整。达到状态限制会标记 truncated。不同进料的能量零点分开。路径仅用于电子能比较，不含熵、覆盖度或微观动力学。
