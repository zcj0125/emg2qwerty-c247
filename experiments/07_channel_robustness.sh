#!/usr/bin/env bash
# (f) Robustness to electrode failure: train once with / without channel
# dropout, then evaluate each checkpoint with k electrodes per band removed
# at test time only (no retraining).
#   bash experiments/07_channel_robustness.sh   # trains both models first
source "$(dirname "$0")/common.sh"
MODEL=${MODEL:-tds_conv_ctc}
if [[ "${SKIP_TRAIN:-0}" != 1 ]]; then
  run robust "${MODEL}_plain" model="$MODEL"
  run robust "${MODEL}_chdrop" model="$MODEL" chan_dropout.drop_prob=0.15
fi
for d in logs/robust/*_s*; do
  [[ -f "$d/results.json" ]] || continue
  grep -q '"trained": true' "$d/results.json" || continue
  ck=$(ls "$d"/checkpoints/epoch*.ckpt | head -1)
  base=$(basename "$d" | sed -E 's/^[0-9_-]+_//; s/_s[0-9]+$//')
  for keep in "16:null" "12:[0,1,2,4,5,6,8,9,10,12,13,14]" "8:[0,2,4,6,8,10,12,14]" "4:[0,4,8,12]"; do
    n=${keep%%:*}; ch=${keep#*:}
    SEEDS=1501 run robust_eval "${base}_test${n}" model="$MODEL" train=False \
      "checkpoint='$ck'" "channel_mask.keep_channels=$ch"
  done
done
