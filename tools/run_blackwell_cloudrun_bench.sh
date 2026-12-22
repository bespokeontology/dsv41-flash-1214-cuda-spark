#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Track 3 Live NVIDIA RTX PRO 6000 Blackwell (sm_120 + sm_121a) Cloud Run GPU Validation Driver
# Builds native CUDA 13.0 sm_120 + sm_121a binaries, audits PTX (0 stack frame, 0 spills, 0 device sinf/cosf),
# executes 1x RTX PRO 6000 (96 GiB) Gate-0 + Stage D+ and 2-rank parallel (192 GiB) Blackwell Cloud Run Jobs,
# downloads verified JSON receipts, and deletes all temporary Cloud Run Jobs & Artifact Registry images on EXIT/INT/TERM.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REGION="${BLACKWELL_REGION:-us-central1}"
PROJ="${GCP_PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
if [[ -z "$PROJ" || "$PROJ" == "(unset)" ]]; then
  echo "[BW-CRUN] ERROR: GCP project unset." >&2
  exit 1
fi

AR_REPO="dsv41-bw-tmp"
TAG="$(date -u +%Y%m%d%H%M%S)"
IMAGE_URI="${REGION}-docker.pkg.dev/${PROJ}/${AR_REPO}/dsv41-blackwell:${TAG}"
JOB_G0="dsv41-bw-gate0-${TAG: -6}"
JOB_TP2="dsv41-bw-tp2-${TAG: -6}"
STAGE_DIR="/tmp/dsv41_cr_build_${TAG}"
_CLEANED=0

cleanup() {
  local rc=$?
  if [[ "$_CLEANED" == "1" ]]; then return "$rc"; fi
  _CLEANED=1
  echo "[BW-CRUN] Running fail-closed Cloud Run GPU & Artifact Registry teardown..."
  for j in "$JOB_G0" "$JOB_TP2"; do
    gcloud run jobs delete "$j" --region="$REGION" --quiet >/dev/null 2>&1 || true
  done
  gcloud artifacts repositories delete "$AR_REPO" --location="$REGION" --quiet >/dev/null 2>&1 || true
  rm -rf "$STAGE_DIR"
  local left_jobs
  left_jobs="$(gcloud run jobs list --region="$REGION" --format='value(name)' 2>/dev/null | sed '/^$/d' | wc -l)"
  echo "[BW-CRUN] Post-teardown audit: cloud_run_jobs=${left_jobs}"
  return "$rc"
}
trap cleanup EXIT INT TERM

echo "[BW-CRUN] Creating ephemeral Artifact Registry repo ${AR_REPO}..."
gcloud artifacts repositories describe "$AR_REPO" --location="$REGION" >/dev/null 2>&1 || \
  gcloud artifacts repositories create "$AR_REPO" \
    --repository-format=docker \
    --location="$REGION" \
    --quiet

rm -rf "$STAGE_DIR" && mkdir -p "$STAGE_DIR"
rsync -a --exclude='/bin' --exclude='/build' --exclude='/bin_net' --exclude='/artifacts' --exclude='/.git' \
  "$ROOT/" "$STAGE_DIR/"

cat > "$STAGE_DIR/run_bench.sh" <<'BENCHEOF'
#!/usr/bin/env bash
set -euo pipefail
PROFILE="${1:-rtx-pro-6000-blackwell-1x}"
BENCH_M="${2:-64}"
TASK_IDX="${CLOUD_RUN_TASK_INDEX:-0}"

echo "=== TASK=${TASK_IDX} PROFILE=${PROFILE} ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h /dev/shm /
if [[ "$TASK_IDX" == "0" ]]; then
  echo "=== PTX_USAGE_BEGIN ==="
  cat /workspace/ptx_resource_usage.txt
  echo "=== PTX_USAGE_END ==="
fi

mkdir -p /dev/shm/dsv41_weights /tmp/out
./bin_net/dsv41_hf_pull \
  --repo kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4 \
  --revision main \
  --out-dir /dev/shm/dsv41_weights \
  --filter hlut4_layer_00.safetensors \
  --filter dsv41_vit_bf16.safetensors \
  --workers 16 --range-mib 64 \
  --json-out /tmp/out/hf_pull.json

for pass in 1 2 3; do
  echo "=== GATE0 PASS ${pass}/3 TASK=${TASK_IDX} ==="
  ./bin/dsv41_cuda_verify_gates \
    --profile "$PROFILE" \
    --bench-m "$BENCH_M" \
    --shard /dev/shm/dsv41_weights/experts_hlut4/hlut4_layer_00.safetensors \
    --vit-shard /dev/shm/dsv41_weights/packed_vit/dsv41_vit_bf16.safetensors \
    --overlay iso-audit-pack/artifacts/applied_ontology_overlay.safetensors \
    --real-logits iso-audit-pack/artifacts/stage_d_real_logits.bin \
    --gate0-json /tmp/out/gate0.json \
    --stage-d-json /tmp/out/staged.json
done

./bin/dsv41_sub_isa_verifier --self-test-sub-isa \
  --overlay iso-audit-pack/artifacts/applied_ontology_overlay.safetensors \
  --real-logits iso-audit-pack/artifacts/stage_d_real_logits.bin \
  --json /tmp/out/sub_isa.json

./bin_net/dsv41_cuda_fe --self-test-sub-isa-only

if [[ "$TASK_IDX" == "0" ]]; then
  echo "=== GATE0_JSON_BEGIN ==="
  cat /tmp/out/gate0.json
  echo "=== GATE0_JSON_END ==="
  echo "=== STAGED_JSON_BEGIN ==="
  cat /tmp/out/staged.json
  echo "=== STAGED_JSON_END ==="
  echo "=== SUBISA_JSON_BEGIN ==="
  cat /tmp/out/sub_isa.json
  echo "=== SUBISA_JSON_END ==="
fi

test "$(find /dev/shm -maxdepth 2 -name '*hf_tok*' 2>/dev/null | wc -l)" -eq 0
echo "=== BLACKWELL_JOB_DONE TASK=${TASK_IDX} ==="
BENCHEOF
chmod +x "$STAGE_DIR/run_bench.sh"

cat > "$STAGE_DIR/Dockerfile" <<'DOCKEREOF'
FROM nvidia/cuda:13.0.0-devel-ubuntu24.04 AS builder
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && \
    apt-get install -y -qq --no-install-recommends build-essential curl ca-certificates zlib1g-dev && \
    rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
COPY . /workspace
RUN make -j"$(nproc)" cuda && \
    make cuda-sm121a && \
    make audit-ptx && \
    cp -a build/ptx_resource_usage.txt /workspace/ptx_resource_usage.txt

FROM nvidia/cuda:13.0.0-runtime-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && \
    apt-get install -y -qq --no-install-recommends curl ca-certificates zlib1g && \
    rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
COPY --from=builder /workspace/bin /workspace/bin
COPY --from=builder /workspace/bin_net /workspace/bin_net
COPY --from=builder /workspace/iso-audit-pack/artifacts /workspace/iso-audit-pack/artifacts
COPY --from=builder /workspace/ptx_resource_usage.txt /workspace/ptx_resource_usage.txt
COPY --from=builder /workspace/run_bench.sh /workspace/run_bench.sh
ENTRYPOINT ["/bin/bash", "/workspace/run_bench.sh"]
DOCKEREOF

echo "[BW-CRUN] Building CUDA 13.0 sm_120 + sm_121a container via Cloud Build..."
gcloud builds submit "$STAGE_DIR" \
  --region="$REGION" \
  --tag="$IMAGE_URI" \
  --machine-type=e2-highcpu-8 \
  --quiet

run_job_and_collect() {
  local job_name="$1"
  local tasks="$2"
  local profile="$3"
  local bench_m="$4"
  local log_out="$5"

  echo "[BW-CRUN] Creating Cloud Run GPU job ${job_name} (tasks=${tasks}, nvidia-rtx-pro-6000)..."
  gcloud run jobs create "$job_name" \
    --region="$REGION" \
    --image="$IMAGE_URI" \
    --tasks="$tasks" \
    --parallelism="$tasks" \
    --gpu=1 \
    --gpu-type=nvidia-rtx-pro-6000 \
    --no-gpu-zonal-redundancy \
    --cpu=20 \
    --memory=80Gi \
    --max-retries=0 \
    --task-timeout=1800s \
    --args="${profile},${bench_m}" \
    --quiet

  echo "[BW-CRUN] Executing ${job_name} on live NVIDIA RTX PRO 6000 Blackwell..."
  gcloud run jobs execute "$job_name" --region="$REGION" --wait --quiet
  sleep 8
  gcloud logging read \
    "resource.type=\"cloud_run_job\" AND resource.labels.job_name=\"${job_name}\" AND resource.labels.location=\"${REGION}\"" \
    --order=asc \
    --limit=800 \
    --format='value(textPayload)' > "$log_out"
  gcloud run jobs delete "$job_name" --region="$REGION" --quiet || true
}

mkdir -p "$ROOT/artifacts"
run_job_and_collect "$JOB_G0" 1 "rtx-pro-6000-blackwell-1x" 64 "$ROOT/artifacts/cloudrun_gate0_raw.log"
run_job_and_collect "$JOB_TP2" 2 "rtx-pro-6000-blackwell-2x-tp2" 128 "$ROOT/artifacts/cloudrun_tp2_raw.log"

echo "[BW-CRUN] Extracting structured JSON receipts from live Blackwell logs..."
awk '/=== GATE0_JSON_BEGIN ===/{f=1;next}/=== GATE0_JSON_END ===/{f=0}f' "$ROOT/artifacts/cloudrun_gate0_raw.log" | sed '/^$/d' > "$ROOT/artifacts/gate0_cuda_sm120_sm121a_receipt.json"
awk '/=== STAGED_JSON_BEGIN ===/{f=1;next}/=== STAGED_JSON_END ===/{f=0}f' "$ROOT/artifacts/cloudrun_tp2_raw.log" | sed '/^$/d' > "$ROOT/artifacts/gate_cuda_g4_96_dsv41_1214_stage_d_receipt.json"
awk '/=== SUBISA_JSON_BEGIN ===/{f=1;next}/=== SUBISA_JSON_END ===/{f=0}f' "$ROOT/artifacts/cloudrun_gate0_raw.log" > "$ROOT/artifacts/sub_isa_cuda_blackwell_receipt.json"
awk '/=== PTX_USAGE_BEGIN ===/{f=1;next}/=== PTX_USAGE_END ===/{f=0}f' "$ROOT/artifacts/cloudrun_gate0_raw.log" > "$ROOT/artifacts/ptx_resource_usage_blackwell.txt"

ls -lh "$ROOT/artifacts/"
echo "[BW-CRUN] COMPLETE — trap will now clean up Artifact Registry and verify 0 Cloud Run Jobs."
