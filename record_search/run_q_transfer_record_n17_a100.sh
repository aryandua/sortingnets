#!/bin/bash
set -euo pipefail

repo_dir=/workspace/sortingnets-record-search
cd "${repo_dir}"

bash record_search/run_q_policy_transfer_n17_a100.sh
bash record_search/run_q_policy_delete_n17_a100.sh
