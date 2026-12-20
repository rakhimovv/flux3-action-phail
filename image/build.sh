#!/bin/bash
# Rebuilds the competition image layer by layer, without Docker, and checks its submitted manifest digest.
#
# The image is a pinned public base (40 layers) plus four appended layers:
#   40  the first weights package (S2_DIR) at /opt/phail/policy, with an empty .ready marker
#   41  opt_phail/: entrypoint.sh, flux_server.py, task_family.py and a first flux_backend.py
#   42  opt_phail_video/: the final flux_backend.py and video_frames.py (it shadows layer 41's copy)
#   43  the second weights package (HT_DIR), also at /opt/phail/policy; this is the one the server loads
# Layer tars are byte-for-byte reproducible: GNU tar, owner 0, no names, mtime 0, fixed file order, mode 0644.
#
# Usage: IMAGE=<registry>/<repo>:<tag> S2_DIR=<dir> HT_DIR=<dir> bash build.sh [check]
#   S2_DIR and HT_DIR each hold config.json, manifest.json and model.safetensors (sha256 in weights/SHA256SUMS).
#   check builds and verifies the four layer tars and pushes nothing. Otherwise the image is pushed to IMAGE, so log in
#   to that registry first (crane auth login). WORK (default: a new temp dir) needs about 15 GB.
#   BASE overrides the base image reference (a mirror of the same digest gives the same layers).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mode=${1:-}
BASE=${BASE:-docker.io/positro/flux3-action@sha256:909aa155295587c0a7e7de2096fc72da19ad780c40919e93dd73a734e4a40bed}
: "${S2_DIR:?set S2_DIR}" "${HT_DIR:?set HT_DIR}"
[ "$mode" = check ] || : "${IMAGE:?set IMAGE}"
WORK=${WORK:-$(mktemp -d)}
for tool in crane jq tar sha256sum python3.12; do command -v "$tool" >/dev/null || { echo "$tool not found" >&2; exit 1; }; done

# 1. The weights must be the exact files the image was built from.
for pkg in "s2:$S2_DIR" "ht6300:$HT_DIR"; do
  grep " ${pkg%%:*}/" "$here/weights/SHA256SUMS" | sed "s# ${pkg%%:*}/# #" | (cd "${pkg#*:}" && sha256sum --quiet -c -)
done

# 2. Pack the weights layers. The files are listed in a fixed order under opt/phail/policy, with no directory entries.
# They are staged as symlinks, so the 7 GB files are not copied.
files=(config.json manifest.json model.safetensors)
rm -rf "$WORK/s2" "$WORK/ht"
for l in "40 s2 $S2_DIR" "43 ht $HT_DIR"; do
  set -- $l
  mkdir -p "$WORK/$2/opt/phail/policy"
  for f in "${files[@]}"; do ln -s "$(cd "$3" && pwd)/$f" "$WORK/$2/opt/phail/policy/$f"; done
  list=("${files[@]}")
  [ "$1" != 40 ] || { : >"$WORK/s2/opt/phail/policy/.ready"; list+=(.ready); }
  tar -C "$WORK/$2" -h --owner=0 --group=0 --numeric-owner --mtime=@0 --mode=0644 -cf "$WORK/$1.tar" \
    "${list[@]/#/opt/phail/policy/}"
done

# Layers 41 and 42 keep the directory entries opt and opt/phail, sorted by name; entrypoint.sh is executable.
for l in "41 opt_phail code" "42 opt_phail_video video"; do
  set -- $l
  rm -rf "$WORK/$3"; mkdir -p "$WORK/$3/opt"; cp -r "$here/$2" "$WORK/$3/opt/phail"
  find "$WORK/$3/opt" -type d -exec chmod 755 {} +
  find "$WORK/$3/opt" -type f -exec chmod 644 {} +
  [ ! -f "$WORK/$3/opt/phail/entrypoint.sh" ] || chmod 755 "$WORK/$3/opt/phail/entrypoint.sh"
  tar -C "$WORK/$3" --owner=0 --group=0 --numeric-owner --mtime=@0 --sort=name -cf "$WORK/$1.tar" opt
done

# 3. Each tar's sha256 is its layer's diff_id.
ok=1
for i in 40 41 42 43; do
  got=sha256:$(sha256sum "$WORK/$i.tar" | cut -d' ' -f1)
  want=$(jq -r ".diff_ids[$i]" "$here/expected_config.json")
  if [ "$got" = "$want" ]; then echo "layer $i ok $got"; else echo "layer $i differs: got $got, want $want" >&2; ok=0; fi
done
[ "$ok" = 1 ] || exit 1
# Regenerate the submitted compressed code layer from its freshly packed source.
manifest="$here/submitted_manifest.json"
code_layer="$WORK/41.tar.gz"
python3.12 - "$WORK/41.tar" "$code_layer" <<'PYCODE'
import gzip
import sys
from pathlib import Path

source, output = map(Path, sys.argv[1:])
output.write_bytes(gzip.compress(source.read_bytes(), compresslevel=9, mtime=0))
PYCODE
code_digest=$(sha256sum "$code_layer")
if [ "sha256:${code_digest%% *}" != "$(jq -er '.layers[41].digest' "$manifest")" ]; then
  echo "Compressed code layer differs; verified with CPython 3.12.16 and zlib 1.3.2" >&2
  exit 1
fi
[ "$mode" != check ] || { echo "check done; nothing pushed"; exit 0; }

# 4. Append the layers to the base and set the environment. --env replaces a variable in place, so the order matches.
env=()
while IFS= read -r e; do env+=(--env "$e"); done < <(jq -r '.Env[]' "$here/expected_config.json" | grep '^FLUX_')
crane mutate "$BASE" --platform linux/amd64 \
  --append "$WORK/40.tar" --append "$code_layer" --append "$WORK/42.tar" --append "$WORK/43.tar" \
  --entrypoint "$(jq -r '.Entrypoint[0]' "$here/expected_config.json")" "${env[@]}" \
  --tag "$IMAGE"
bash "$here/verify.sh" "$IMAGE"
expected=$(sha256sum "$manifest")
got=$(crane digest "$IMAGE")
if [ "$got" != "sha256:${expected%% *}" ]; then
  echo "Manifest digest differs: got $got, want sha256:${expected%% *}" >&2
  exit 1
fi
echo "PASS  submitted manifest digest $got"
