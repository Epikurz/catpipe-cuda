# TurboMACE 解离终态弛豫保护

解离生成的 FS 候选默认启用单帧隔离。普通单点、独立 optimize、IS、HPNN、NEB、Dimer 和 TS 判据保持原行为。保护在固定胞 TurboMACE 0.1.1 的批量求值回调中运行，兼容动态补位和跨反应 FS 合批。

每次能量和力求值后、更新 LBFGS 前，检测以下情况。

- 不同原子之间的周期性距离小于 0.50 Å，记为 collapse。这个阈值用于阻止严重塌缩，不能判定成键或证明构型物理合理。
- 坐标、能量或力出现非有限值，记为 nonfinite。固定原子原始力复算也检查非有限值。

在 CUDA 上使用 opt/fs_guard.cu，每帧分别计算。CPU 或没有 nvcc 的环境使用 PyTorch。周期方向要求晶胞相对面间距大于 1 Å，保证阈值以内的短程接触可用分数坐标取整找到。未标记的驱动失败、编译错误、显存不足和固定原子检查错误仍然上报。保护不会补强模型短程排斥，也没有对原子间距做强制修正。

发生拒绝时，反应目录下的 fs_rejections.json 记录 frame（从 0 开始的 FS 序号）、parent（输入 IS 序号）、bond（断键两原子编号）、reason、steps 和 distance_A（仅严重塌缩有值）。final 事件和报告记录 rejected 总数。若全部候选被拒绝，保留诊断并报告反应失败。

初始枚举可照常导出。优化结构与力文件、去重、识别和配对排除拒绝帧。调用方应使用 out.indices["all"] 遍历有结果的帧。out.results 保持原长度，拒绝的位置是 RejectedFS，不能用于能量计算。

使用含 PyTorch、ASE 和 TurboMACE 的开发环境运行回归。

```bash
PYTHONPATH=src CATPIPE_TMACE="$MODEL" python -m pytest -q tests/test_fs_guard.py
```

MODEL 指向支持 Fe 的可信  .tmace 文件。缺少模型或 CUDA 时，相关测试按条件跳过。
