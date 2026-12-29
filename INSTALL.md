# 安装与验证

以下为 Linux 或 WSL2 的 CUDA 12.8 环境示例。实际运行需要 NVIDIA 驱动、GPU、兼容的 C++20 编译器、BLAS 开发头文件与 CUDA Toolkit。请确认 nvcc 在 PATH 中。使用其他 Torch 构建时，需同时调整 PyG 扩展的版本。

```bash
sudo apt-get install build-essential libblas-dev libgomp1
conda create -n catpipe python=3.10 pip -y
conda activate catpipe
export PYTHONNOUSERSITE=1
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
nvidia-smi
nvcc --version
g++ --version
```

在源码根目录执行。内置版使用 scikit-build-core、CMake、Ninja 和 nanobind。pip 默认在隔离构建环境安装这些工具。请确保构建时能看到目标显卡，自动架构选择依赖显卡探测。

```bash
constraints=requirements/cc120.txt
python -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.9.1+cu128'
python -m pip install -c "$constraints" numpy scipy
python -m pip install --no-index --no-deps --only-binary=:all: \
  -f https://data.pyg.org/whl/torch-2.9.0+cu128.html \
  -c "$constraints" torch-cluster torch-scatter
export CMAKE_BUILD_PARALLEL_LEVEL=4
python -m pip install -c "$constraints" '.[arc]'
python -m pip check
catpipe --version
catpipe doctor
```

## 编译选项

- 默认编译 CPU 与 CUDA 推理核心。手动指定显卡架构时，在 pip 安装前设置 `export CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=86"`。例如 RTX 3090 用 86，RTX 4060 用 89，RTX 5080 用 120。编译多架构可以写成 `86;89;120`，需要支持相应架构的 Toolkit。
- 在没有 GPU 的构建节点上可以显式指定架构。仅需 CPU 推理核心时可在安装前设置 `export TURBOMACE_CUDA=OFF`。CPU 构建无法执行 CC 的 GPU 过渡态搜索。
- 已装外部 TurboMACE 时可以保留。CC 只导入自己的 `catpipe_turbomace`，不提供上游导出、MD 或 LAMMPS 工具。需要转换模型时请另用上游导出环境。
- 可以运行 `python -c "import catpipe_turbomace._core as c; print(c.__file__, c.has_cuda, c.has_dispersion)"`。CUDA 构建应输出模块路径及 True、False。最后的 False 只指上游 D3/D4。
- 内置版移除了 `d3_backend = "turbomace"`。原先依赖上游色散的任务请使用原环境续算。变更色散时请另建项目。

## 外部输入

- 请使用可信的 SphConv3 TorchScript 导出文件或兼容的 TurboMACE 导出文件。模型和表面使用本地路径传入。通过 GUI 或菜单可从当前目录和 ~/models 选择模型。
- 若使用 CC 原生 D3，请在启动前将环境变量 `CATPIPE_D3_TABLE` 指向自行取得的兼容 `parameters.f32.gz`。程序会先校验解压数据，再加载 GPU 内核。该表为小端 float32，解压后 SHA-256 为 `3cc71366ce0589e0f2aa86db162aeff4852744af505ebd3fecd8a8311da18ed9`。
- 若模型不需要外加色散，在 TOML 的 [calculator] 下显式设置 `dispersion = "none"`。HPNN 模板默认开启 D3。请勿在缺少参数时自动改变计算方法。
- 在本地使用 GUI，不要分享包含访问密钥的地址。避免提交运行目录、含有本机路径的项目文件和终端输出。

## 测试

```bash
python -m pip install -c "$constraints" pytest
python -m pytest -q
```

没有 GPU 或外部输入时，部分集成测试会跳过。首次运行请用自己的模型和表面完成单点检查。

EquiformerV2 用户请在基础环境安装完成后，按[独立推理环境配置](docs/BACKENDS.md#eqv2)准备 FAIR-Chem 和可信模型。
