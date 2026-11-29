#!/usr/bin/env bash
# (d) Training-data efficiency: number of training sessions (16 available).
source "$(dirname "$0")/common.sh"
MODEL=${MODEL:-tds_conv_ctc}
for k in ${SESSIONS:-1 2 4 8 16}; do
  run data "${MODEL}_sess${k}" model="$MODEL" datamodule.max_train_sessions="$k"
done
