#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"

export NO_PROXY="${NO_PROXY:-},aigc-api.hkust-gz.edu.cn"
export no_proxy="${no_proxy:-},aigc-api.hkust-gz.edu.cn"

if [[ -d /data/ctz/yezzi/aiaa3102/cache ]]; then
  export SUPERAGENT_CACHE_DIR="/data/ctz/yezzi/aiaa3102/cache"
  export HF_HOME="/data/ctz/yezzi/aiaa3102/cache/huggingface"
  export TORCH_HOME="/data/ctz/yezzi/aiaa3102/cache/torch"
  export TIMM_CACHE_DIR="/data/ctz/yezzi/aiaa3102/cache/timm"
  export MPLCONFIGDIR="/data/ctz/yezzi/aiaa3102/cache/matplotlib"
  export TMPDIR="/data/ctz/yezzi/aiaa3102/tmp"
fi

if [[ -z "${SUPERAGENT_API_KEY:-}" ]]; then
  if [[ ! -f .secrets/school_api_key ]]; then
    echo 'Missing course key. Save it to .secrets/school_api_key' >&2
    exit 2
  fi
  IFS= read -r SUPERAGENT_API_KEY < .secrets/school_api_key
  export SUPERAGENT_API_KEY
fi

if [[ $# -lt 2 ]]; then
  echo 'Usage: bash run_v2.sh TASK_DIR OUTPUT_DIR [solve options...]' >&2
  exit 2
fi

task_dir="$1"
out_dir="$2"
shift 2

exec .venv/bin/python -m superagent solve --task-dir "$task_dir" --output "$out_dir" \
  --provider "${SUPERAGENT_PROVIDER:-configs/provider.v2_flash.json}" "$@"
