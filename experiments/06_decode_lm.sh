#!/usr/bin/env bash
# (f) Decoding: re-evaluate trained checkpoints with CTC beam search + the
# 6-gram character LM shipped in models/lm (no retraining).
#   bash experiments/06_decode_lm.sh logs/arch/<run_dir> [more run dirs...]
source "$(dirname "$0")/common.sh"
for d in "$@"; do
  ck=$(ls "$d"/checkpoints/epoch*.ckpt | head -1)
  model=$(grep -E '^- model=' "$d"/hydra_configs/overrides.yaml | sed 's/- model=//')
  tag=$(basename "$d" | sed -E 's/^[0-9_-]+_//; s/_s[0-9]+$//')
  overrides=$(grep -vE '^- \+*(model|exp_name|tag|seed|dataset\.root|trainer\.[a-z_]+|num_workers|batch_size|train|checkpoint|decoder)=' \
              "$d"/hydra_configs/overrides.yaml | sed 's/^- //' | tr '\n' ' ' || true)
  SEEDS=1501 run decode "${tag}_beamlm" model="$model" train=False \
    "checkpoint='$ck'" decoder=ctc_beam $overrides
done
