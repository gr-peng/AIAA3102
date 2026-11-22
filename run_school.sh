#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"
# This school hostname resolves to a campus-private address. Preserve other proxy settings.
export NO_PROXY="${NO_PROXY:-},aigc-api.hkust-gz.edu.cn"
export no_proxy="${no_proxy:-},aigc-api.hkust-gz.edu.cn"
if [[ -z "${SUPERAGENT_API_KEY:-}" ]]; then
  if [[ ! -f .secrets/school_api_key ]]; then
    echo 'Missing course key. Run: .venv/bin/python configure_key.py' >&2
    exit 2
  fi
  IFS= read -r SUPERAGENT_API_KEY < .secrets/school_api_key
  export SUPERAGENT_API_KEY
fi
if [[ $# -lt 2 ]]; then
  echo 'Usage: bash run_school.sh TASK_JSON OUTPUT_DIRECTORY [other run options]' >&2
  exit 2
fi
task_path="$1"
run_path="$2"
shift 2
exec .venv/bin/python -m superagent "${SUPERAGENT_ENGINE:-research}" --task "$task_path" --output "$run_path" \
  --planner llm --provider configs/provider.research.json "$@"
