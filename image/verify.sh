#!/bin/bash
# Usage: bash verify.sh <image reference>
# Compares the image's layer diff_ids, Env, Entrypoint, Cmd, WorkingDir, ExposedPorts and User with
# expected_config.json and prints one PASS or FAIL line per item. Exit status 1 if any item fails.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
got=$(crane config "${1:?usage: verify.sh <image reference>}")
want=$(cat "$here/expected_config.json")
fail=0
row() { # row <name> <got json> <want json>
  if [ "$2" = "$3" ]; then printf 'PASS  %s\n' "$1"; else printf 'FAIL  %s\n' "$1"; fail=1; fi
}
n=$(jq '.diff_ids|length' <<<"$want")
row "layer count ($n)" "$(jq '.rootfs.diff_ids|length' <<<"$got")" "$n"
for ((i = 0; i < n; i++)); do
  row "layer $i diff_id" "$(jq -c ".rootfs.diff_ids[$i]" <<<"$got")" "$(jq -c ".diff_ids[$i]" <<<"$want")"
done
for k in Env Entrypoint Cmd WorkingDir ExposedPorts User; do
  row "$k" "$(jq -c ".config.$k" <<<"$got")" "$(jq -c ".$k" <<<"$want")"
done
[ "$fail" = 0 ] && echo "ALL PASS" || echo "SOME FAILED"
exit "$fail"
