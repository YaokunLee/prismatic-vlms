# Prismatic VLMs 环境配置指引

## 1. 安装 uv（持久化配置）

```bash
export UV_INSTALL_DIR="/workspace/uv"
export PATH="$UV_INSTALL_DIR/bin:$PATH"
curl -fsSL https://astral.sh/uv/install.sh | sh
```

将 uv 加入 shell 启动脚本（例如 `~/.bashrc`）：

```bash
cat <<'EOF' >> ~/.bashrc
export PATH="/workspace/uv:$PATH"
export UV_PYTHON_INSTALL_DIR="/workspace/uv/python"
EOF
```

> 推荐做法：使用 `learn/config/setup_uv_path.sh`（已同步到 `/workspace/startup/setup_uv_path.sh`）在启动阶段自动创建 `/workspace/uv/python`、清理旧 PATH、设置 `UV_PYTHON_INSTALL_DIR` 并自动执行一次 `uv python install 3.10`。这样 uv 的解释器始终位于持久卷 `/workspace`，重启后不会失效。

用法：

指定安装 python 版本

/workspace/uv/uv venv --python 3.10 /workspace/env/prismatic-vlms

### 验证

```bash
uv --version
which uv
cat ~/.bashrc | grep uv
```

预期输出：

- `uv --version`：显示 `uv 0.9.7`（或更新版本）
- `which uv`：`/workspace/uv/bin/uv`
- `cat ~/.bashrc | grep uv`：能看到 `export PATH="/workspace/uv/bin:$PATH"`

若 `which uv` 仍指向 `/usr/bin/uv`，说明 PATH 优先级不够，需要重新加载 shell 或将 `/workspace/uv/bin` 提到最前。

## 2. 创建 Python 虚拟环境

```bash
mkdir -p /workspace/env/prismatic-vlms
UV_PYTHON_INSTALL_DIR=/workspace/uv/python /workspace/uv/uv venv /workspace/env/prismatic-vlms --python 3.10
source /workspace/env/prismatic-vlms/bin/activate
```

`pyvenv.cfg` 中的 `home` 应当指向 `/workspace/uv/python/cpython-...`，确认虚拟环境绑定了持久化解释器。

激活后务必确认 Python 与 pip 均来自虚拟环境：

```bash
which python
which pip
```

预期输出：

- `which python`：`/workspace/env/prismatic-vlms/bin/python`
- `which pip`：`/workspace/env/prismatic-vlms/bin/pip`

若 `pip` 指向 `/usr/local/bin/pip`，说明仍在使用系统 pip。此时安装的包都会落到系统 Python，虚拟环境不会收到任何依赖。

### pip 指向系统环境时的处理

1. 使用如下方式安装依赖，确保 pip 与当前 Python 绑定：
   ```bash
   python -m pip install <package>
   ```
2. 如需修正虚拟环境内缺失的 pip，可运行：
   ```bash
   /workspace/env/prismatic-vlms/bin/python -m ensurepip --upgrade
   /workspace/env/prismatic-vlms/bin/python -m pip install --upgrade pip setuptools wheel
   ```
3. 之后所有安装命令都以 `python -m pip` 或 venv 中的 pip 路径执行。

## 3. 安装依赖

```bash
python -m pip install torch==2.2.1 torchvision==0.17.1 torchaudio==2.2.1 \
    --index-url https://download.pytorch.org/whl/cu121
python -m pip install transformers==4.38.1
# flash-attn 依赖 CUDA + git，若缺少 git 可运行 /workspace/startup/install_git.sh
python -m pip install flash-attn==2.5.5 --no-build-isolation
```

这里 torchvision==0.17.1，readme 里面写错了，不能装 0.17.0

执行 python -m pip install flash-attn==2.5.5 --no-build-isolation 时，可能报错：

### 报错一：没安装 setuptools

```
python -m pip install --upgrade pip setuptools wheel
```

### 报错二：NumPy 与 PyTorch 的版本冲突

执行 python -m pip install --upgrade pip setuptools wheel 时，可能报错

- PyTorch 2.2.1/cu121 官方轮子仍基于 NumPy 1.x 编译。新环境安装 torch 时，pip 会同时拉取最新 NumPy（目前是 2.3.3）。
- 当 torch 导入它的 C 扩展模块时，会发现扩展依赖的是 NumPy 1.x ABI，与 NumPy 2.x 不兼容，从而报错。

解决方案：

1. **降级 NumPy**：

   ```bash
   python -m pip install "numpy<2"
   ```

   让 torch 使用兼容的 1.x 版本。
2. **等待/升级到支持 NumPy 2.x 的 torch 版本**，但这取决于上游轮子何时发布。

完成上述调整后再安装 `flash-attn`，即可避免因 NumPy 冲突导致的导入失败。

### 报错三：在 CPU-only pod 上，找不到 GUDA Toolkit

```
› (prismatic-vlms) root@7d3d64b90a0c:/# python - << 'EOF'
import torch
print("torch version:", torch.__version__)
print("cuda compiled:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
EOFtorch version: 2.2.1+cu121
cuda compiled: 12.1
cuda available: False
```

torch.version.cuda 只是告诉你目前安装的 PyTorch 是针对 CUDA 12.1 编译的，并不代表系统里真有 CUDA Toolkit 或 GPU。torch.cuda.is_available() 为 False 就说明：虽然 Python 里有 CUDA 绑定，但运行时既没有 GPU 设备驱动，也没有完整 CUDA runtime。

flash-attn 的安装需要本地的 CUDA Toolkit（包含 nvcc、头文件和 libcuda 等），它会在编译扩展时查找 CUDA_HOME、nvcc。你现在这个 CPU-only Pod 没有这些工具链，所以 setup 直接报“CUDA_HOME environment variable is not set”。即使 PyTorch 报出 +cu121，没有 GPU + 没有Toolkit 仍然无法编译 flash-attn。

如果目前只是准备环境、不打算在这个 Pod 上运行 GPU 代码，你可以先跳过 flash-attn 的安装。等把网络盘挂到有 GPU 的 Pod 再：

1. 使用带 CUDA Toolkit 的镜像或手动安装 CUDA；
2. 设置 CUDA_HOME 并确认 nvcc --version 正常；
3. 重新装 flash-attn（最好也确认 torch.cuda.is_available() 为 True）。

在纯 CPU 节点上，是没办法编译或使用 flash-attn 的。

> **镜像选择建议**：若启动 pod 时使用 `ubuntu:latest` 之类的基础镜像，即使连接了 GPU，也只有驱动而没有 CUDA Toolkit，`nvcc`/`CUDA_HOME` 均不存在，需要手动安装（`apt install nvidia-cuda-toolkit` 或 NVIDIA 官方 CUDA 12.x 包）。若改用 `runpod/pytorch:2.2.0-py3.10-cuda12.1.1-devel-ubuntu22.04` 这样的 *devel* 镜像，`nvcc` 和完整 Toolkit 已预装，安装 flash-attn 会顺畅得多。

以下代码还未执行：

```
```bash
git clone https://github.com/TRI-ML/prismatic-vlms
cd prismatic-vlms
pip install -e .

# 训练阶段还需要 Flash-Attention 2（https://github.com/Dao-AILab/flash-attention）
pip install packaging ninja

# 验证 Ninja => 正常情况下应返回退出码 0
ninja --version; echo $?

# 安装 Flash Attention 2
#   =>> 如遇构建问题，可先执行 `pip cache remove flash_attn`
pip install flash-attn --no-build-isolation
```

## 4. FAQ：pip 在系统环境时依赖被装到哪里？

如果在未激活虚拟环境的情况下直接运行 `pip install ...`，pip 会把包安装到系统 Python（例如 `/usr/lib/python3/dist-packages` 或 `/usr/local/lib/python3.10/dist-packages`）。这意味着：

- 这些包不会出现在 `/workspace/env/<env>/lib/python3.10/site-packages` 中，虚拟环境无法直接使用。
- 未来升级/清理系统 Python 或切换容器镜像时，这些依赖可能被覆盖或丢失。
- `pip list`/`python -m pip list` 在系统环境和虚拟环境中的输出会不一致，容易造成“环境污染”。

建议：

1. 激活虚拟环境再运行 `pip install`。或显式使用 `python -m pip install ...`，其中 `python` 必须是虚拟环境的可执行文件。
2. 若误装到了系统环境，可使用 `pip uninstall <package>` 并在虚拟环境中重新安装，确保所有依赖集中管理。

## 5. 启动脚本与系统依赖

- `/workspace/startup/setup_uv_path.sh`：在每次启动时设置 PATH、`UV_PYTHON_INSTALL_DIR`，并把 `uv python install 3.10` 的安装目录固定到 `/workspace/uv/python`。
- `/workspace/startup/install_tmux.sh`：安装 tmux（已有）。
- `/workspace/startup/install_git.sh`：执行 `apt-get update && apt-get install -y git`，确保诸如 `flash-attn` 这些依赖 git 的包在 metadata 阶段不会失败。
- `learn/config/start_command.md` 提供建议的启动命令：
  ```bash

  bash -c "/workspace/startup/setup_uv_path.sh; \
           /workspace/startup/install_tmux.sh; \
           /workspace/startup/install_git.sh; \
           /workspace/startup/start_sshd.sh; \
           sleep infinity"
  ```

只要使用同一网络卷 `/workspace`，这些脚本会在每次 pod 启动时自动执行，保证 uv、tmux、git 都配置完毕。

`pip` 会始终写入它所绑定的 Python（即 `which pip` 的对应解释器）。如果 `which pip` 返回 `/usr/local/bin/pip`，则所有包都会安装到系统 Python 的 `site-packages` 中，与当前虚拟环境完全无关。除非使用 `python -m pip` 或显式调用虚拟环境内的 pip，否则 venv 内无法获得这些依赖。
