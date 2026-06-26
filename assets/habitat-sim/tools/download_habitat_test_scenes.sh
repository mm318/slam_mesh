#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
candidate_roots=(
  "${script_dir}/.."
  "${script_dir}/../../../assets/habitat-sim"
)

habitat_root=""
for candidate_root in "${candidate_roots[@]}"; do
  if [ -f "${candidate_root}/data/default.pbr_config.json" ] && \
     [ -f "${candidate_root}/tools/datasets_download.py" ]; then
    habitat_root="$(cd "${candidate_root}" && pwd)"
    break
  fi
done

if [ -z "${habitat_root}" ]; then
  echo "Could not resolve the Habitat runtime asset root." >&2
  exit 1
fi

python3 "${script_dir}/datasets_download.py" \
  --uids habitat_test_scenes \
  --data-path "${habitat_root}/data" \
  "$@"
