#!/usr/bin/env bash
# Shared settings for all experiment scripts. Override via env vars, e.g.
#   EPOCHS=60 SEEDS="1501 1502 1503" bash experiments/01_arch.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
EPOCHS=${EPOCHS:-40}            # handout reference: 40 epochs ~ 1 h on Colab
ACCEL=${ACCEL:-gpu}
NUM_WORKERS=${NUM_WORKERS:-4}
BATCH=${BATCH:-32}
SEEDS=${SEEDS:-1501}
DATA_ROOT=${DATA_ROOT:-$PWD/data}
DRY=${DRY:-0}                   # DRY=1 prints commands without running
EXTRA=${EXTRA:-}                # extra hydra overrides appended to every run

# run <exp_name> <tag> [hydra overrides...]
run() {
  local exp=$1 tag=$2; shift 2
  for seed in $SEEDS; do
    # Skip runs that already finished (safe to re-launch a script after a
    # VM restart / SSH drop). FORCE=1 re-runs anyway.
    if [[ "${FORCE:-0}" != 1 ]] && compgen -G "logs/$exp/*[0-9]_${tag}_s${seed}/results.json" >/dev/null; then
      echo "=== skip $exp/${tag}_s${seed} (already done)"
      continue
    fi
    local cmd=("$PY" -m emg2qwerty.train
      exp_name="$exp" tag="${tag}_s${seed}" seed="$seed"
      dataset.root="$DATA_ROOT"
      trainer.accelerator="$ACCEL" trainer.devices=1
      trainer.max_epochs="$EPOCHS"
      num_workers="$NUM_WORKERS" batch_size="$BATCH"
      "$@" $EXTRA)
    echo ">>> ${cmd[*]}"
    if [[ "$DRY" != 1 ]]; then "${cmd[@]}"; fi
  done
}

# Augmentations that are ON by default in the baseline recipe; used to
# switch them off for the augmentation ablation.
NO_ROT='band_rotation.transform.offsets=[0]'
NO_JIT='temporal_jitter.max_offset=0'
NO_SPEC='specaug.n_time_masks=0 specaug.n_freq_masks=0'
