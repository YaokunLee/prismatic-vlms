#!/usr/bin/env bash
set -euo pipefail

echo "[tmux-install] Updating apt sources..."
apt-get update

echo "[tmux-install] Installing tmux..."
apt-get install -y tmux

echo "[tmux-install] Done."
