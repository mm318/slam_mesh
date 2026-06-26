#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
habitat_root="$(cd "${script_dir}/.." && pwd)"

python3 "${script_dir}/datasets_download.py" \
  --uids habitat_test_scenes \
  --data-path "${habitat_root}/data" \
  "$@"
