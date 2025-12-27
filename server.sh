#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="${BASH_SOURCE[0]}"
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
CONFIG_FILE="$SCRIPT_DIR/server_config.sh"

echo "[server] Script path: $SCRIPT_PATH"
echo "[server] Config file: $CONFIG_FILE"

if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "[server] Missing config file at $CONFIG_FILE" >&2
  exit 1
fi
# shellcheck source=/dev/null
source "$CONFIG_FILE"

if [[ ${#PYTHON_ENVS[@]} -eq 0 ]]; then
  echo "[server] PYTHON_ENVS is empty in config" >&2
fi
if [[ ${#PROJECT_ROOTS[@]} -eq 0 ]]; then
  echo "[server] PROJECT_ROOTS is empty in config" >&2
fi

hide_cursor() { tput civis; }
show_cursor() { tput cnorm; }
cleanup() { show_cursor; }
trap cleanup EXIT

menu_select() {
  local prompt="$1"; shift
  local options=("$@")
  local selected=0
  hide_cursor
  while true; do
    echo "$prompt"
    for i in "${!options[@]}"; do
      if [[ $i -eq $selected ]]; then
        printf " > %s\n" "${options[$i]}"
      else
        printf "   %s\n" "${options[$i]}"
      fi
    done
    read -rsn1 key
    if [[ $key == $'\x1b' ]]; then
      read -rsn2 key
      case "$key" in
        "[A") ((selected--));;
        "[B") ((selected++));;
      esac
    elif [[ $key == "" ]]; then
      show_cursor
      echo $selected
      return
    fi
    if (( selected < 0 )); then
      selected=$((${#options[@]}-1))
    fi
    if (( selected >= ${#options[@]} )); then
      selected=0
    fi
    tput cuu $(( ${#options[@]} + 1 ))
    tput ed
  done
}

check_sourced() {
  if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "[提示] 为了让激活环境/切换目录在当前 shell 生效，请使用 'source server.sh' 运行此脚本。" >&2
    return 1
  fi
  return 0
}

activate_env() {
  if [[ ${#PYTHON_ENVS[@]} -eq 0 ]]; then
    echo "[server] 配置中没有 Python 环境" >&2
    return
  fi
  local labels=()
  local paths=()
  local entry name path
  for entry in "${PYTHON_ENVS[@]}"; do
    IFS='|' read -r name path <<<"$entry"
    labels+=("$name => $path")
    paths+=("$path")
  done
  local idx
  idx=$(menu_select "选择要激活的 Python 环境 (Enter 确认)：" "${labels[@]}")
  echo "[server] 激活环境: ${labels[$idx]}"
  if check_sourced; then
    # shellcheck disable=SC1090
    source "${paths[$idx]}"
  fi
}

install_tmux() {
  echo "[server] 安装 tmux..."
  sudo apt-get update && sudo apt-get install -y tmux
}

change_directory() {
  if [[ ${#PROJECT_ROOTS[@]} -eq 0 ]]; then
    echo "[server] 配置中没有项目路径" >&2
    return
  fi
  local labels=()
  local paths=()
  local entry name path
  for entry in "${PROJECT_ROOTS[@]}"; do
    IFS='|' read -r name path <<<"$entry"
    labels+=("$name => $path")
    paths+=("$path")
  done
  local idx
  idx=$(menu_select "选择要进入的项目根目录 (Enter 确认)：" "${labels[@]}")
  echo "[server] 切换目录: ${labels[$idx]}"
  if check_sourced; then
    cd "${paths[$idx]}"
  else
    echo "[server] (预览) 运行 'cd ${paths[$idx]}'" >&2
  fi
}

main_menu() {
  local actions=(
    "激活 Python 虚拟环境"
    "安装 tmux"
    "切换到项目根目录"
    "退出"
  )
  while true; do
    local choice
    choice=$(menu_select "选择要执行的操作 (Enter 确认)：" "${actions[@]}")
    case $choice in
      0) activate_env ;;
      1) install_tmux ;;
      2) change_directory ;;
      3) echo "Bye!"; return ;;
    esac
    read -rp "按 Enter 返回主菜单..." _
    clear
  done
}

main_menu
