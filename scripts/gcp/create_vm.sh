#!/usr/bin/env bash
# Run on YOUR LAPTOP (needs gcloud CLI, `gcloud auth login` done).
# Creates one T4 GPU VM from Google's Deep Learning VM image (NVIDIA driver
# preinstalled). Costs money while RUNNING -> stop it when idle:
#   gcloud compute instances stop $VM --zone $ZONE
set -euo pipefail
PROJECT=${PROJECT:?set PROJECT=<your GCP project id>}
VM=${VM:-emg-t4}
ZONE=${ZONE:-us-west1-b}            # if "no T4 available", try us-central1-a / us-east1-c
MACHINE=${MACHINE:-n1-standard-8}   # 8 vCPU / 30 GB: enough dataloader workers for the GPU
GPU=${GPU:-nvidia-tesla-t4}
DISK_GB=${DISK_GB:-100}
SPOT=${SPOT:-0}                     # SPOT=1 ~1/3 the price but can be preempted at any time
# List current families with:
#   gcloud compute images list --project deeplearning-platform-release --filter="family~common-cu" --format="value(family)" | sort -u
IMAGE_FAMILY=${IMAGE_FAMILY:-common-cu129-ubuntu-2204-nvidia-580}

extra=()
if [[ "$SPOT" == 1 ]]; then
  extra+=(--provisioning-model=SPOT --instance-termination-action=STOP)
else
  extra+=(--maintenance-policy=TERMINATE)
fi

gcloud compute instances create "$VM" \
  --project "$PROJECT" --zone "$ZONE" \
  --machine-type "$MACHINE" \
  --accelerator "type=$GPU,count=1" \
  --image-family "$IMAGE_FAMILY" --image-project deeplearning-platform-release \
  --boot-disk-size "${DISK_GB}GB" --boot-disk-type pd-balanced \
  --metadata install-nvidia-driver=True \
  "${extra[@]}"

echo
echo "Next:"
echo "  # code (without the local .venv / data / logs); or git clone your private repo on the VM"
echo "  tar --exclude=.venv --exclude=data --exclude=logs --exclude=.git -czf code.tgz -C .. emg2qwerty"
echo "  gcloud compute scp --zone $ZONE code.tgz $VM:~/ && gcloud compute ssh --zone $ZONE $VM --command 'tar xzf code.tgz'"
echo "  gcloud compute scp --recurse --zone $ZONE data $VM:~/emg2qwerty/       # the 18 .hdf5 files"
echo "  gcloud compute ssh --zone $ZONE $VM"
echo "  bash ~/emg2qwerty/scripts/gcp/setup_vm.sh"
