#!/bin/bash

set -e

BASHRC="/root/.bashrc"
PATH_LINE='export PATH="/workspace/uv:$PATH"'
UV_LINE='export UV_PYTHON_INSTALL_DIR="/workspace/uv/python"'
UV_INSTALL_DIR="/workspace/uv/python"

mkdir -p "$UV_INSTALL_DIR"
touch "$BASHRC"

# 移除旧的 /workspace/uv/bin 配置，防止 PATH 里残留错误目录
sed -i '/\/workspace\/uv\/bin/d' "$BASHRC"

if ! grep -Fxq "$PATH_LINE" "$BASHRC"; then
    echo "$PATH_LINE" >> "$BASHRC"
fi

if ! grep -Fxq "$UV_LINE" "$BASHRC"; then
    echo "$UV_LINE" >> "$BASHRC"
fi

export PATH="/workspace/uv:$PATH"
export UV_PYTHON_INSTALL_DIR="$UV_INSTALL_DIR"

# 如果持久化目录里还没有 3.10，则自动安装一份
if ! ls "$UV_INSTALL_DIR"/cpython-3.10.* >/dev/null 2>&1; then
    /workspace/uv/uv python install 3.10
fi
