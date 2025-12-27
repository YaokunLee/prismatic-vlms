## 问题

在安装 `flash-attn==2.5.5`（`pip install flash-attn==2.5.5 --no-build-isolation`）时，`setup.py` 启动的子进程需要调用 `git` 检查源码版本，但运行 `subprocess.run(["git", ...])` 时抛出 `FileNotFoundError: [Errno 2] No such file or directory: 'git'`。RunPod 的基础镜像默认没有预装 git，且之前的启动脚本也没有自动安装。

## 现象

- `pip install` 在 `Preparing metadata (pyproject.toml)` 阶段失败，报错包含 `FileNotFoundError: 'git'`。
- 证明问题来自系统缺少 git，与虚拟环境或 pip 无关。
- 重启 pod 后环境会恢复到没有 git 的干净状态，因此即使手动 `apt install git`，下次重启仍需重复操作。

## 解决方案

1. 新建脚本 `learn/config/install_git.sh`，内容如下：
   ```bash
   #!/bin/bash
   set -e
   apt-get update -y
   DEBIAN_FRONTEND=noninteractive apt-get install -y git
   ```
2. 将该脚本复制到 `/workspace/startup/install_git.sh` 并赋予执行权限。
3. 更新启动命令（`learn/config/start_command.md`），按顺序执行：
   ```
   /workspace/startup/setup_uv_path.sh;
   /workspace/startup/install_tmux.sh;
   /workspace/startup/install_git.sh;
   sleep infinity
   ```
   这样每次 pod 启动时都会自动安装 git，避免重复手动 `apt install`。
4. 首次手动运行 `/workspace/startup/install_git.sh` 验证安装成功后，再次执行 `pip install flash-attn==2.5.5 --no-build-isolation` 即可通过。
