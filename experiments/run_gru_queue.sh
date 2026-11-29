#!/usr/bin/env bash
# Full ablation queue on the GRU encoder (picked from 01_arch: 16.6% test CER,
# fastest of the strong models). Run on the GPU VM inside tmux:
#   tmux new -s q 'bash experiments/run_gru_queue.sh 2>&1 | tee -a queue.log'
# Safe to re-launch: finished runs are skipped (see common.sh).
# With AUTO_SHUTDOWN=1 the VM powers off when done, but only after the
# results were pulled (~/PULLED exists) or 30 min have passed.
cd "$(dirname "$0")/.."
source .venv/bin/activate
export NUM_WORKERS=${NUM_WORKERS:-6} EPOCHS=${EPOCHS:-40} MODEL=gru

step() { echo "##### $(date) START $1"; shift; "$@" || echo "##### FAILED: $*"; echo "##### $(date) END"; }

# The default configuration of every study == the arch/gru run: reuse it.
G=$(ls -d logs/arch/*[0-9]_gru_s1501)
for p in "augment gru_default" "channels gru_c16" "data gru_sess16" \
         "sampling gru_2000Hz" "robust gru_plain"; do
  python scripts/reuse_run.py "$G" $p
done

step data      bash experiments/05_data_efficiency.sh
step channels  bash experiments/03_channels.sh
step augment   bash experiments/02_augment.sh
step sampling  bash experiments/04_sampling.sh
step robust    bash experiments/07_channel_robustness.sh
step seeds     env SEEDS="1502 1503" MODELS="gru lstm tds_lstm conformer" bash experiments/01_arch.sh

echo "##### ALL DONE $(date)"
if [[ "${AUTO_SHUTDOWN:-0}" == 1 ]]; then
  for i in $(seq 1 30); do [[ -f ~/PULLED ]] && break; sleep 60; done
  sudo shutdown -h now
fi
