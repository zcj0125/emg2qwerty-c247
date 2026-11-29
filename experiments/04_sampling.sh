#!/usr/bin/env bash
# (e) Sampling-rate study. Raw EMG is anti-alias filtered and decimated by
# FACTOR; STFT size/hop are scaled so the model always sees 125 Hz frames,
# i.e. only the available frequency band (Nyquist = fs/2) changes.
source "$(dirname "$0")/common.sh"
MODEL=${MODEL:-tds_conv_ctc}
#        factor fs     n_fft hop in_features freq_mask n_freq_masks
CONFIGS=("1 2000Hz 64 16 528 4 2"
         "2 1000Hz 32 8  272 2 2"
         "4 500Hz  16 4  144 1 2"
         "8 250Hz  8  2  80  1 1"
         "16 125Hz 4  1  48  0 0")
for c in "${CONFIGS[@]}"; do
  read -r f name nfft hop inf fm nfm <<<"$c"
  run sampling "${MODEL}_${name}" model="$MODEL" resample.factor="$f" \
    logspec.n_fft="$nfft" logspec.hop_length="$hop" module.in_features="$inf" \
    specaug.freq_mask_param="$fm" specaug.n_freq_masks="$nfm"
done
