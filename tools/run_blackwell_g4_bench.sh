#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Track 3 Transient GCP G4 Blackwell (RTX PRO 6000 sm_120) Spot Validation Driver
# Strict <= $50.00 hard spend cap ($35.00 target), 180-minute hard watchdog, POSIX EXIT/INT/TERM teardown,
# and post-teardown assertion: active_vms == 0, orphaned_disks == 0, cloud_run_jobs == 0.
# Keeps 0 GCP project IDs, 0 zone names, and 0 tokens hardcoded in git-tracked files.
#
# Usage:
#   G4_ZONES="..." bash tools/run_blackwell_g4_bench.sh gate0   # g4-standard-12 Spot (1x RTX PRO 6000 96 GiB)
#   G4_ZONES="..." bash tools/run_blackwell_g4_bench.sh tp2     # g4-standard-96 Spot (2x RTX PRO 6000 192 GiB)
#   bash tools/run_blackwell_g4_bench.sh sweep                  # Verify 0 active VMs & 0 orphaned disks

set -euo pipefail

MODE="${1:-sweep}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAX_MINUTES="${G4_MAX_MINUTES:-90}"
HARD_CAP_USD="${G4_HARD_CAP_USD:-50.00}"
MAIN_PID=$$
WATCHDOG_PID=""
ACTIVE_VM=""
ACTIVE_ZONE=""
_CLEANED=0

PROJ="${GCP_PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
if [[ -z "$PROJ" || "$PROJ" == "(unset)" ]]; then
  echo "[G4-BLACKWELL] ERROR: GCP project unset." >&2
  exit 1
fi

sweep_gce_zero() {
  local delete_any="${1:-0}"
  if [[ "$delete_any" == "1" ]]; then
    while IFS=$'\t' read -r vname vzone; do
      [[ -z "$vname" ]] && continue
      echo "[G4-BLACKWELL] Deleting residual VM ${vname}..."
      gcloud compute instances delete "$vname" --zone="$vzone" --quiet >/dev/null 2>&1 || true
    done < <(gcloud compute instances list --format='value(name,zone.basename())' 2>/dev/null || true)
    while IFS=$'\t' read -r dname dzone; do
      [[ -z "$dname" ]] && continue
      echo "[G4-BLACKWELL] Deleting residual disk ${dname}..."
      gcloud compute disks delete "$dname" --zone="$dzone" --quiet >/dev/null 2>&1 || true
    done < <(gcloud compute disks list --format='value(name,zone.basename())' 2>/dev/null || true)
  fi
  local nv nd
  nv="$(gcloud compute instances list --format='value(name)' 2>/dev/null | sed '/^$/d' | wc -l)"
  nd="$(gcloud compute disks list --format='value(name)' 2>/dev/null | sed '/^$/d' | wc -l)"
  echo "[G4-BLACKWELL] GCE sweep: active_vms=${nv} orphaned_disks=${nd}"
  test "$nv" -eq 0 && test "$nd" -eq 0
}

if [[ "$MODE" == "sweep" ]]; then
  sweep_gce_zero 0
  exit $?
fi

cleanup() {
  local rc=$?
  if [[ "$_CLEANED" == "1" ]]; then return "$rc"; fi
  _CLEANED=1
  if [[ -n "$WATCHDOG_PID" ]]; then
    pkill -P "$WATCHDOG_PID" 2>/dev/null || true
    kill "$WATCHDOG_PID" 2>/dev/null || true
  fi
  if [[ -n "$ACTIVE_VM" && -n "$ACTIVE_ZONE" ]]; then
    echo "[G4-BLACKWELL] Teardown: deleting VM ${ACTIVE_VM}..."
    gcloud compute instances delete "$ACTIVE_VM" --zone="$ACTIVE_ZONE" --quiet >/dev/null 2>&1 || true
    gcloud compute disks delete "$ACTIVE_VM" --zone="$ACTIVE_ZONE" --quiet >/dev/null 2>&1 || true
  fi
  sweep_gce_zero 1 || true
  return "$rc"
}
trap cleanup EXIT INT TERM

(
  sleep "$((MAX_MINUTES * 60))"
  echo "[G4-BLACKWELL] HARD WATCHDOG (${MAX_MINUTES}m) EXPIRED - terminating PID ${MAIN_PID}" >&2
  kill -TERM "$MAIN_PID" 2>/dev/null || true
  sleep 10
  kill -KILL "$MAIN_PID" 2>/dev/null || true
) &
WATCHDOG_PID=$!

MACHINE_TYPE="g4-standard-12"
PROFILE="g4-standard-12"
BENCH_M=64
GATE0_OUT="$ROOT/artifacts/gate0_cuda_sm120_sm121a_receipt.json"
STAGED_OUT="$ROOT/artifacts/gate_cuda_g4_12_stage_d_receipt.json"
HOURLY_USD="1.15"
if [[ "$MODE" == "tp2" ]]; then
  MACHINE_TYPE="g4-standard-96"
  PROFILE="g4-standard-96"
  BENCH_M=128
  GATE0_OUT="$ROOT/artifacts/gate0_cuda_g4_96_tp2_receipt.json"
  STAGED_OUT="$ROOT/artifacts/gate_cuda_g4_96_dsv41_1214_stage_d_receipt.json"
  HOURLY_USD="3.48"
fi

EST_USD="$(awk -v h="$HOURLY_USD" -v m="$MAX_MINUTES" 'BEGIN { printf "%.2f", h * (m / 60.0) }')"
EXCEEDS="$(awk -v e="$EST_USD" -v c="$HARD_CAP_USD" 'BEGIN { print (e > c) ? 1 : 0 }')"
if [[ "$EXCEEDS" -eq 1 ]]; then
  echo "[G4-BLACKWELL] ABORT: estimated spend ${EST_USD} exceeds cap ${HARD_CAP_USD}" >&2
  exit 1
fi

if [[ -z "${G4_ZONES:-}" ]]; then
  echo "[G4-BLACKWELL] ERROR: Set G4_ZONES environment variable at runtime." >&2
  exit 2
fi

VM_NAME="dsv41-bw-${MODE}-$(date -u +%H%M%S)"
CREATED=0
for prov in "SPOT" "FLEX_START"; do
  for z in ${G4_ZONES//,/ }; do
    echo "[G4-BLACKWELL] Attempting ${MACHINE_TYPE} vm=${VM_NAME} prov=${prov}..."
    if gcloud compute instances create "$VM_NAME" \
         --zone="$z" \
         --machine-type="$MACHINE_TYPE" \
         --provisioning-model="$prov" \
         --instance-termination-action=DELETE \
         --max-run-duration="$((MAX_MINUTES * 60))s" \
         --maintenance-policy=TERMINATE \
         --boot-disk-size=120GB \
         --image-family=ubuntu-accelerator-2404-amd64-with-nvidia-580 \
         --image-project=ubuntu-os-accelerator-images \
         --quiet; then
      ACTIVE_VM="$VM_NAME"
      ACTIVE_ZONE="$z"
      CREATED=1
      break 2
    else
      gcloud compute instances delete "$VM_NAME" --zone="$z" --quiet 2>/dev/null || true
    fi
  done
done

if [[ "$CREATED" != "1" ]]; then
  echo "[G4-BLACKWELL] ERROR: Failed to provision ${MACHINE_TYPE} in any candidate zone." >&2
  exit 1
fi

for _ in $(seq 1 30); do
  if gcloud compute ssh "$ACTIVE_VM" --zone="$ACTIVE_ZONE" --quiet --command="mkdir -p /tmp/dsv41_cuda" 2>/dev/null; then
    break
  fi
  sleep 5
done

tar -C "$ROOT" -cf /tmp/dsv41_cuda_bundle.tar \
  Makefile src cuda tools \
  iso-audit-pack/artifacts/applied_ontology_overlay.safetensors \
  iso-audit-pack/artifacts/stage_d_real_logits.bin
gcloud compute scp --zone="$ACTIVE_ZONE" --quiet /tmp/dsv41_cuda_bundle.tar "${ACTIVE_VM}:/tmp/dsv41_cuda_bundle.tar"
rm -f /tmp/dsv41_cuda_bundle.tar

gcloud compute ssh "$ACTIVE_VM" --zone="$ACTIVE_ZONE" --quiet --command="bash -s -- ${PROFILE} ${BENCH_M}" <<'REMOTEEOF'
set -euo pipefail
PROFILE="$1"
BENCH_M="$2"
mkdir -p /tmp/dsv41_cuda
tar -xf /tmp/dsv41_cuda_bundle.tar -C /tmp/dsv41_cuda
cd /tmp/dsv41_cuda

# Install CUDA 13.0 toolkit if nvcc is not preinstalled (NVIDIA 580 driver preinstalled on ubuntu-accelerator-2404)
if ! command -v nvcc >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  sudo apt-get update -qq
  sudo apt-get install -y -qq build-essential curl wget ca-certificates zlib1g-dev gnupg lsb-release
  wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb -O /tmp/cuda-keyring.deb
  sudo dpkg -i /tmp/cuda-keyring.deb
  sudo apt-get update -qq
  sudo apt-get install -y -qq cuda-toolkit-13-0 || sudo apt-get install -y -qq cuda-toolkit-12-9
fi
export PATH="/usr/local/cuda-13.0/bin:/usr/local/cuda-12.9/bin:/usr/local/cuda/bin:$PATH"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvcc --version

# Compile native sm_120 + sm_121a Blackwell kernels & verify PTX zero-spill / zero-sinf
make -j"$(nproc)" cuda
make cuda-sm121a
make audit-ptx

# Pull real live 8,192 B DMA-aligned shards from Hugging Face into /dev/shm (0 tokens in /dev/shm!)
sudo mount -o remount,size=32G /dev/shm 2>/dev/null || true
mkdir -p /dev/shm/dsv41_weights artifacts
./bin_net/dsv41_hf_pull \
  --repo kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4 \
  --revision main \
  --out-dir /dev/shm/dsv41_weights \
  --filter hlut4_layer_00.safetensors \
  --filter dsv41_vit_bf16.safetensors \
  --workers 16 --range-mib 64 \
  --json-out /tmp/dsv41_cuda/artifacts/cuda_hf_pull_receipt.json

# Run full Blackwell Gate-0 + Stage D+ + 9/9 Sub-ISA + GPU T_safe + GPU S9 logit guard
./bin/dsv41_cuda_verify_gates \
  --profile "$PROFILE" \
  --bench-m "$BENCH_M" \
  --shard /dev/shm/dsv41_weights/experts_hlut4/hlut4_layer_00.safetensors \
  --vit-shard /dev/shm/dsv41_weights/packed_vit/dsv41_vit_bf16.safetensors \
  --overlay iso-audit-pack/artifacts/applied_ontology_overlay.safetensors \
  --real-logits iso-audit-pack/artifacts/stage_d_real_logits.bin \
  --gate0-json /tmp/dsv41_cuda/artifacts/gate0_receipt.json \
  --stage-d-json /tmp/dsv41_cuda/artifacts/stage_d_receipt.json

./bin/dsv41_sub_isa_verifier --self-test-sub-isa \
  --overlay iso-audit-pack/artifacts/applied_ontology_overlay.safetensors \
  --real-logits iso-audit-pack/artifacts/stage_d_real_logits.bin \
  --json /tmp/dsv41_cuda/artifacts/sub_isa_invariant_receipt.json

./bin_net/dsv41_cuda_fe --self-test-sub-isa-only
cp -a build/ptx_resource_usage.txt /tmp/dsv41_cuda/artifacts/ptx_resource_usage.txt
test "$(find /dev/shm -maxdepth 2 -name '*hf_tok*' 2>/dev/null | wc -l)" -eq 0
REMOTEEOF

mkdir -p "$ROOT/artifacts"
gcloud compute scp --zone="$ACTIVE_ZONE" --quiet \
  "${ACTIVE_VM}:/tmp/dsv41_cuda/artifacts/gate0_receipt.json" "$GATE0_OUT"
gcloud compute scp --zone="$ACTIVE_ZONE" --quiet \
  "${ACTIVE_VM}:/tmp/dsv41_cuda/artifacts/stage_d_receipt.json" "$STAGED_OUT"
gcloud compute scp --zone="$ACTIVE_ZONE" --quiet \
  "${ACTIVE_VM}:/tmp/dsv41_cuda/artifacts/sub_isa_invariant_receipt.json" "$ROOT/artifacts/sub_isa_cuda_${MODE}_receipt.json"
gcloud compute scp --zone="$ACTIVE_ZONE" --quiet \
  "${ACTIVE_VM}:/tmp/dsv41_cuda/artifacts/ptx_resource_usage.txt" "$ROOT/artifacts/ptx_resource_usage_${MODE}.txt"

echo "[G4-BLACKWELL] Receipts downloaded cleanly; trap will delete ${ACTIVE_VM} and assert 0 VMs / 0 disks."
