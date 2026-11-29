#!/usr/bin/env bash
# (c) Channel ablation: electrodes kept per band (evenly spaced around the
# band) and single-hand decoding. Removed electrodes are zeroed in
# train/val/test so the architecture stays fixed.
source "$(dirname "$0")/common.sh"
MODEL=${MODEL:-tds_conv_ctc}
M="model=$MODEL"
run channels "${MODEL}_c16" $M
run channels "${MODEL}_c8"  $M 'channel_mask.keep_channels=[0,2,4,6,8,10,12,14]'
run channels "${MODEL}_c4"  $M 'channel_mask.keep_channels=[0,4,8,12]'
run channels "${MODEL}_c2"  $M 'channel_mask.keep_channels=[0,8]'
run channels "${MODEL}_c1"  $M 'channel_mask.keep_channels=[0]'
run channels "${MODEL}_left_only"  $M 'channel_mask.keep_bands=[0]'
run channels "${MODEL}_right_only" $M 'channel_mask.keep_bands=[1]'
