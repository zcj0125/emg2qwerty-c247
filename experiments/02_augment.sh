#!/usr/bin/env bash
# (b) Data augmentation ablation on one fixed model (pick the best from 01).
#   MODEL=tds_lstm bash experiments/02_augment.sh
source "$(dirname "$0")/common.sh"
MODEL=${MODEL:-tds_conv_ctc}
M="model=$MODEL"
VARIANTS=${VARIANTS:-"default none no_rotation no_jitter no_specaug gain noise chan_dropout time_stretch all_new"}
for v in $VARIANTS; do
  case $v in
    default)      run augment "${MODEL}_default" $M ;;
    none)         run augment "${MODEL}_none" $M $NO_ROT $NO_JIT $NO_SPEC ;;
    no_rotation)  run augment "${MODEL}_no_rotation" $M $NO_ROT ;;
    no_jitter)    run augment "${MODEL}_no_jitter" $M $NO_JIT ;;
    no_specaug)   run augment "${MODEL}_no_specaug" $M $NO_SPEC ;;
    gain)         run augment "${MODEL}_gain" $M chan_gain.max_gain=2.0 chan_gain.p=0.5 ;;
    noise)        run augment "${MODEL}_noise" $M noise.p=0.5 noise.min_snr_db=10 noise.max_snr_db=30 ;;
    chan_dropout) run augment "${MODEL}_chan_dropout" $M chan_dropout.drop_prob=0.1 ;;
    time_stretch) run augment "${MODEL}_time_stretch" $M time_stretch.max_rate=0.15 time_stretch.p=0.5 ;;
    all_new)      run augment "${MODEL}_all_new" $M chan_gain.max_gain=2.0 chan_gain.p=0.5 \
                      noise.p=0.5 chan_dropout.drop_prob=0.1 time_stretch.max_rate=0.15 time_stretch.p=0.5 ;;
  esac
done
