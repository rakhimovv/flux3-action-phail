#!/usr/bin/env bash
# One datagen shard: simulated expert episodes of one task family on training houses, written under $OUT/datagen.
# Needs a MolmoSpaces checkout with its virtualenv (PYTHON) and the MolmoSpaces assets and cache
# (MLSPACES_ASSETS_DIR, MLSPACES_CACHE_DIR; the assets are downloaded once beforehand, the shard runs offline).
# Knobs: FAMILY (pick, place_on, open, close, next_to), SEED, TARGET (episodes), MAX_WALL_S, DATASET (procthor-10k),
#   GL (osmesa forces CPU rendering; task sampling can still ask for EGL, so prefer a GPU), WORKERS (default: up to 3,
#   bounded by the cgroup CPU quota; each worker holds several GB of memory),
#   STRICT_ONLY=1 (keep only episodes the strict_v1 check passes; pick, place_on, next_to),
#   STRICT_HOLD_STEPS_PLACE=32 or STRICT_HOLD_SEC_PLACE (place_on and next_to hold; steps win; default 1 s),
#   CAMERA_NOISE_SCALE and START_JOINT_NOISE_RAD (pose randomisation),
#   EXCLUDE_HOUSES (whitespace-separated house indices, written to $OUT/exclude_houses.txt, so that shards of one
#   dataset take disjoint houses).
# Run from the repository root.
set -uo pipefail
FAMILY=${FAMILY:-place_on} SEED=${SEED:-0} TARGET=${TARGET:-10} MAX_WALL_S=${MAX_WALL_S:-9000}
DATASET=${DATASET:-procthor-10k}
out=${OUT:?set OUT to the output directory}
python=${PYTHON:?set PYTHON to the MolmoSpaces virtualenv interpreter}
export MLSPACES_ASSETS_DIR=${MLSPACES_ASSETS_DIR:?} MLSPACES_CACHE_DIR=${MLSPACES_CACHE_DIR:?} HF_HUB_OFFLINE=1
benchmark=$(find -L "$MLSPACES_ASSETS_DIR/benchmarks" -name benchmark.json -type f -print -quit)
if [ -z "$benchmark" ] || [ ! -d "$MLSPACES_CACHE_DIR" ]; then
  echo "datagen: need a benchmark.json under MLSPACES_ASSETS_DIR/benchmarks and an existing MLSPACES_CACHE_DIR" >&2
  exit 1
fi
mkdir -p "$out"
say() { echo "datagen: $*"; }

if [ "${GL:-}" != osmesa ] && nvidia-smi -L > /dev/null 2>&1; then
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
elif [ "${GL:-}" = egl ]; then
  echo "datagen: EGL requested but no NVIDIA GPU detected" >&2
  exit 1
else
  export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
fi
read -r quota period < /sys/fs/cgroup/cpu.max
workers=3
[ "$quota" = max ] || workers=$(( quota / period < 3 ? quota / period : 3 ))
[ "$workers" -ge 1 ] || workers=1
workers=${WORKERS:-$workers}
say "gl=$MUJOCO_GL workers=$workers family=$FAMILY dataset=$DATASET seed=$SEED"

[ -z "${EXCLUDE_HOUSES:-}" ] || printf '%s\n' $EXCLUDE_HOUSES > "$out/exclude_houses.txt" || exit 1
# datagen_droid.py imports success_profile.py and shipped_benchmarks.py from eval/.
[ "${LONG_TAIL:-}" = 1 ] || LONG_TAIL=
PYTHONPATH=eval${PYTHONPATH:+:$PYTHONPATH} "$python" data/datagen_droid.py --family "$FAMILY" --dataset "$DATASET" --target "$TARGET" \
  --workers "$workers" --seed "$SEED" --max-wall-s "$MAX_WALL_S" --out "$out/datagen" \
  --camera-noise-scale "${CAMERA_NOISE_SCALE:-1}" --start-joint-noise-rad "${START_JOINT_NOISE_RAD:-0}" \
  ${LONG_TAIL:+--long-tail --banned-uids "${BANNED_UIDS:?set BANNED_UIDS for long-tail sampling}"} ${EXCLUDE_HOUSES:+--exclude-houses "$out/exclude_houses.txt"} \
  ${NO_PLACEMENT_VISIBILITY:+--no-placement-visibility} ${OPEN_PCT:+--open-pct "$OPEN_PCT"} ${STRICT_ONLY:+--strict-only}
rc=$?
say "driver rc=$rc"
exit "$rc"
