#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

config="${1:?SorterHunter config path is required}"
binary=/workspace/sortingnets-record-search/SorterHunter/SorterHunter

cd /workspace/sortingnets-record-search/SorterHunter
exec stdbuf -oL -eL "${binary}" "${config}"
