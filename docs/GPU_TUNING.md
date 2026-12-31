# HPNN2 与 TurboMACE 反应网络 GPU 预计算

在准备运行的 GPU 上，使用真实项目的表面、固定原子、可信的 HPNN2 或 .tmace 模型和 D3 设置。请先让其他 GPU 任务结束。编号菜单选 30，或在 GUI 打开已保存的项目，点击「GPU 预计算」。命令行等价用法如下。

```bash
catpipe tune -c catpipe.toml
catpipe check -c catpipe.tuned.toml
catpipe run -c catpipe.tuned.toml
```

原配置和已有计算目录保持不变。预计算只写同目录的 `catpipe.tuned.toml` 与 `catpipe.tuned.json`，已有同名文件会阻止写入。推荐配置指向独立的 `run-tuned` 目录，已有目录则顺延编号。菜单或 GUI 需要重新打开推荐 TOML 再启动。恢复既有任务仍用它原来的配置。

## HPNN2 自动调优

在项目 TOML 的 `[calculator]` 中设 `batch_size = "auto"`。每次 `catpipe run` 和 `catpipe resume` 都会在当前设备上重新测量，计时和显存记录保存在输出目录的 `autotune.json`。原始计划与续算签名保持不变。显式 `[performance]` 项优先，并发度最多为配置的 `parallel_reactions`。整数批量跳过启动实测，仍启用运行时 OOM 降批。单独执行 `catpipe tune` 会将实测结果写为固定批量。

HPNN2 的 IS 和 FS 最多各取 64 帧，短测最多 6 步。候选包含 1、2、4、8、16、32、48、64。根据可用显存和前一档的 PyTorch 保留显存峰值提前停止，目标余量为总显存的 20%。单帧可运行但达不到余量时，报告记录 `reserve_unmet`。余量无法保证，特别是其他进程临时占用显存时。运行中按求解器、原子数和邻居表宽度或差分阶数记住降批上限，退出进程后清除。最小批量仍失败会报错。

For HPNN2, set `batch_size = "auto"` under `[calculator]` to benchmark the current GPU on each run or resume. Inspect `autotune.json` in the output directory. The 20% memory reserve is a target. Fixed batches skip calibration and retain CUDA OOM backoff. Learned limits last for the current engine instance.

## 扫描参数

可通过 `--max-batch 256 --max-paths 32 --repeats 2` 调整默认扫描范围和计时次数。每个候选先预热一次，再做 CUDA 同步计时。每项取单位工作量耗时的中位数，在最快值的 3% 以内优先选较小的批。帧数上限还受可用显存、样本原子数和后端限制。显存估算只用于限制试探范围。报告中的 Torch 保留显存峰值不包含全部原生 CUDA 内存，测后空闲显存也不能代表瞬时最低值。

| 配置 | 控制内容 |
|---|---|
| `search.parallel_reactions` | 静态并行 NEB 下的跨反应并发数。动态增图时保留原设置 |
| `performance.surface_batch` | 裸表面和各单碳缺陷的弛豫 |
| `performance.is_batch`、`fs_batch` | 吸附物初态、解离末态及转移两端的弛豫 |
| `performance.endpoint_batch` | 进入 NEB 前两端结构再弛豫 |
| `performance.neb_batch` | 同次求力处理的内部图像总数，补搜索共用 |
| `performance.dimer_slots` | 同时参与 Dimer 迭代的路径上限，结束后动态补位 |
| `performance.freq_batch`、`full_freq_batch` | 单条路径上局部、全自由原子频率计算的位移帧数 |
| `performance.downhill_batch` | 双下坡同时弛豫的结构数 |

各阶段只添加适用的参数。未指定的项沿用原有逻辑。显式的单反应求解器批大小优先。预计算保留搜索预算、收敛阈值、验证规则、`batch_is` 和 `batch_fs`。HPNN 项目不启用这组参数。

## 读取计时报告

- `selected` 是写入 TOML 的推荐值。`trials` 记录各候选的工作量、重复计时、状态和显存。TurboMACE 的 FS 短测后保留最快的两档和参加短测的原批大小，最多再弛豫 64 步。发生复测时短测数据在 `fs_screen` 中。
- `schedule` 中的 `blocks` 按工作量除以批大小向上取整。例如 14 条路径各有 3 张内部图，批大小 42 时每步一块。假设全部改用 5 张内部图，70 张需要两块。频率按中心差分的 6N 帧计算。反应窗口、动态补位和弛豫的块数只表示样本的名义批次，实跑时会受提前收敛、反应分组和补搜索影响。
- 短步弛豫裸表面后生成代表性吸附物，优先选择大解离反应物。FS 使用生成的产物样本或 IS 代理，按需重复并微扰。NEB 以吸附物垂直移动 0.35 Å 构造短路径，Dimer 用竖直初始方向。转移反应的单吸附物代理可能低估共吸附规模。预计算不会产出可归档的鞍点。
- 阶段吞吐量无法保证整个网络最快。批大小可能改变浮点累积和收敛路径，特别是在达到首个 Verified 就停止时。比较时同时检查 `pipeline.jsonl` 总耗时、尝试对数、`results/timing.csv`、`results/best_verified_ts.csv` 的命中与绝对能量。换 GPU、模型、表面规模或 D3 后端后建议重测。

