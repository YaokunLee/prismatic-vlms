# 后台运行命令：nohup & tmux 简介

## 1. `nohup` 用法

适合一次性执行命令、把输出写到日志后放到后台。SSH 断开后进程仍会运行。

### 基本示例

```bash
nohup python scripts/preprocess.py --dataset_id "llava-v1.5-instruct" --root_dir . \
    > preprocess.log 2>&1 &
```

- `nohup`：忽略挂起信号（SSH 断开也不会终止）
- `>`：将标准输出重定向到 `preprocess.log`
- `2>&1`：标准错误也写入同一日志
- `&`：命令在后台运行

### 常用配套操作

```bash
# 查看后台任务
jobs -l

# 根据 PID 终止
kill <PID>

# 实时查看日志
tail -f preprocess.log
```

## 2. `tmux` 用法

适合需要交互、监控输出的长时任务。tmux 会话可随时退出/重新连接。

### 创建新会话

```bash
tmux new -s mysession
```

进入会话后运行你需要的命令（如 `torchrun ...`）。

### 暂离会话（任务继续运行）

按 `Ctrl+B` 然后按 `D`（detach）。

### 重新连接

```bash
tmux attach -t mysession
```

若有多个会话，可先 `tmux ls` 查看列表。

### 退出会话并结束任务

在 tmux 会话中直接 `exit` 或停止所有进程，再 detach，tmux 会话就会结束。

---

- `nohup` 适合“运行一次、只需要日志”的场景；
- `tmux` 更适合需要实时交互、调试或同时运行多个命令的情况。两者都能防止 SSH 断开导致任务中断，可根据需求选择。

### 安装 tmux（Debian/Ubuntu）

```bash
apt-get update && apt-get install -y tmux
```

若你在 RunPod 等需要持久化配置的环境，可将以上命令写入 `workspace/setup.sh` 并在每次 Pod 初始化后执行该脚本，避免手动重复安装。
