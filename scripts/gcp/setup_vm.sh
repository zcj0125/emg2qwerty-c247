#!/usr/bin/env bash
# Run ON THE VM once: creates a venv with the pinned deps, checks GPU + data.
set -euo pipefail
cd "$(dirname "$0")/../.."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
sudo apt-get update -qq && sudo apt-get install -y -qq tmux python3-venv python3-dev build-essential cmake libboost-program-options-dev libboost-system-dev libboost-thread-dev libboost-test-dev zlib1g-dev libbz2-dev liblzma-dev >/dev/null
rm -rf .venv
python3 -m venv .venv
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
pip install -q tabulate matplotlib
python - <<'PY'
import torch, yaml, pathlib
print("torch", torch.__version__, "cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
cfg = yaml.safe_load(open("config/user/single_user.yaml"))["dataset"]
names = [s["session"] for k in ("train", "val", "test") for s in cfg[k]]
missing = [n for n in names if not pathlib.Path(f"data/{n}.hdf5").exists()]
print(f"data: {len(names)-len(missing)}/{len(names)} sessions present")
for n in missing: print("  MISSING", n)
PY
echo
echo "Ready. Start a tmux session so runs survive SSH disconnects:"
echo "  tmux new -s exp"
echo "  source .venv/bin/activate && NUM_WORKERS=6 MODELS=tds_conv_ctc bash experiments/01_arch.sh 2>&1 | tee -a run.log"
echo "Detach: Ctrl-b d    Re-attach: tmux attach -t exp"
