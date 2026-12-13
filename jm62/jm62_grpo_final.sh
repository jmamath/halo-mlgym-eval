#!/bin/zsh
# JM-62 final forecaster: the GRPO round 1 recipe on all 8 collection seeds. Round 1's base-Mini groups (seeds 201-205,
# 208) are reused; seeds 206 and 207 get the same sampling (base Mini, 8 replies, orders 0 and 2, temperature 1.0).
# Then one offline GRPO training job and the adapter converted for vLLM. Each step is skipped when its output exists.
set -u
REPO=${0:A:h:h}
source $REPO/jm62/env.sh
HALO=${HALO_DIR:?set HALO_DIR to your checkout of the Halo fork}
G=data/jm62_grpo
A=$TRAJ/jm62_grpo
OUT=jm62-grpo/final
cd $REPO
echo "commit $(git rev-parse --short HEAD) $(date +%T)"
export HOSTED_VLLM_API_KEY=$($PY -c "from huggingface_hub import get_token; print(get_token())")

if [[ ! -f $G/final_extra/train/train.jsonl ]]; then
  JOB=$($HF jobs run --detach --name jm62-grpo-final-serve --flavor h200 --timeout 1h --expose 8000 \
    $VLLM vllm serve thinkingmachines/Inkling-2-Mini --served-model-name inkling-2-mini --reasoning-parser inkling \
    --max-model-len 131072 --no-enable-prefix-caching --port 8000 2>&1 \
    | grep -o 'https://[0-9a-f]*--8000' | head -1 | sed 's#https://##; s#--8000##')
  echo "serve job: $JOB $(date +%T)"
  [[ -n $JOB ]] || exit 1
  URL=https://$JOB--8000.hf.jobs/v1
  for i in {1..80}; do
    code=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $HOSTED_VLLM_API_KEY" $URL/models)
    [[ $code == 200 ]] && break
    sleep 15
  done
  echo "server status $code at $(date +%T)"
  ok=1
  [[ $code == 200 ]] && $PY sample_forecast_grpo.py --host_url $URL --model inkling-2-mini --train data/jm62_sft/seeds_206_207 \
    --rotations 0 2 --seed 1 --out $G/final_extra && ok=0
  $HF jobs cancel $HF_NAMESPACE/$JOB; echo "serve job cancelled $(date +%T)"
  (( ok == 0 )) || { echo "sampling failed"; exit 1; }
fi

mkdir -p $G/final/train
cat $G/round1/train/train.jsonl $G/final_extra/train/train.jsonl > $G/final/train/train.jsonl
echo "final trains on $(wc -l < $G/final/train/train.jsonl | tr -d ' ') groups"

if [[ ! -f $A/halo/final/done ]]; then
  JOB=$($HF jobs run --detach --name jm62-grpo-final-train --flavor h200 --timeout 2h --secrets HF_TOKEN \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v $REPO/$G/final/train:/data:ro -v $HALO/examples/grpo/offline/inkling2:/configs:ro \
    -v $HALO_OUTPUTS:/outputs $HALO_IMAGE -- \
    halo launch grpo/offline /configs/offline-grpo-inkling2-mini-1gpu-lora-mlgym-forecast.yaml --output_dir=/outputs/$OUT 2>&1 \
    | grep -o '[0-9a-f]\{24\}' | head -1)
  echo "train job: $JOB $(date +%T)"
  [[ -n $JOB ]] || exit 1
  $HF jobs wait $HF_NAMESPACE/$JOB >/dev/null 2>&1
  stage=$($HF jobs inspect $JOB | grep -o "'stage': '[A-Z_]*'" | head -1 | cut -d"'" -f4)
  echo "train job ended $stage $(date +%T)"
  [[ $stage == COMPLETED ]] || exit 1
  mkdir -p $A/halo/final && touch $A/halo/final/done
fi

ckpt=$($HF buckets ls $HALO_OUTPUTS/$OUT 2>/dev/null | grep -o "$OUT/checkpoint-[0-9]*" | sort -t- -k3 -n | tail -1)
[[ -n $ckpt ]] || { echo "no checkpoint under $OUT"; exit 1; }
for f in adapter_config.json adapter_model.safetensors; do
  $HF buckets cp $HALO_OUTPUTS/$ckpt/$f $A/halo/final/$f >/dev/null 2>&1 || exit 1
done
$HF buckets cp $HALO_OUTPUTS/$OUT/log/run.log $A/halo/final/run.log >/dev/null 2>&1
$PY convert_adapter.py $A/halo/final $A/vllm_adapters/grpo-final 2>&1 | grep -v PyTorch | tail -1
echo "all done $(date +%T)"
