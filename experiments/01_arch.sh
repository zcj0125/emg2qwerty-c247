#!/usr/bin/env bash
# (a) REQUIRED: architecture comparison on subject 89335547.
#   MODELS="lstm gru" bash experiments/01_arch.sh   # run a subset
source "$(dirname "$0")/common.sh"
MODELS=${MODELS:-"tds_conv_ctc rnn gru lstm lstm_uni tds_lstm tds_gru transformer conformer"}
for m in $MODELS; do
  run arch "$m" model="$m"
done
