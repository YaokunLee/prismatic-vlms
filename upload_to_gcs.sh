#!/usr/bin/env bash
set -euo pipefail

# 默认使用的 Service Account 凭证路径，可在执行时用第1个参数覆盖
SA_JSON="${1:-$HOME/.config/gcloud/pod_data_manage.json}"

# 本地项目根目录（脚本所在目录）
PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"

# 目标 GCS 路径
DEST="gs://pod_network_volumn_nukaoyil/pod_workspace/projects/prismatic-vlms"

if ! command -v gsutil >/dev/null 2>&1; then
  echo "未找到 gsutil，请先安装 Google Cloud SDK (gcloud/gsutil)。" >&2
  exit 1
fi

if [ ! -f "$SA_JSON" ]; then
  echo "未找到 service account JSON: $SA_JSON" >&2
  echo "用法: $0 /path/to/your-service.json" >&2
  exit 1
fi

export GOOGLE_APPLICATION_CREDENTIALS="$SA_JSON"

echo "同步本地目录: $PROJECT_ROOT"
echo "到 GCS:        $DEST"

# 如需调整排除规则，可修改正则
gsutil -m rsync -r -x "^\.(git|DS_Store)/|^runs/|^logs/" "$PROJECT_ROOT" "$DEST"
