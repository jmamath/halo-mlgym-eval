#!/bin/zsh
# JM-62 held-out check at temperature 0.7, 8 replies per point and prompt: base Inkling 2 Mini and the
# GRPO round 1 and round 2 adapters, on one H200 vLLM job cancelled on exit.
set -u
REPO=${0:A:h:h}
source $REPO/jm62/env.sh
cd $REPO
echo "commit $(git rev-parse --short HEAD) $(date +%T)"
JOB=$($HF jobs run --detach --name jm62-heldout-t07 --flavor h200 --timeout 1h --expose 8000 \
  -v $TRAJ/jm62_grpo/vllm_adapters:/grpo:ro \
  $VLLM vllm serve thinkingmachines/Inkling-2-Mini \
  --served-model-name inkling-2-mini --reasoning-parser inkling --max-model-len 131072 --no-enable-prefix-caching --port 8000 \
  --enable-lora --max-lora-rank 16 --max-loras 2 \
  --lora-modules grpo-round1=/grpo/grpo-round1 grpo-round2=/grpo/grpo-round2 2>&1 \
  | grep -o 'https://[0-9a-f]*--8000' | head -1 | sed 's#https://##; s#--8000##')
echo "job: $JOB $(date +%T)"
[[ -n $JOB ]] || exit 1
trap '$HF jobs cancel $HF_NAMESPACE/$JOB; echo "job cancelled $(date +%T)"' EXIT
URL=https://$JOB--8000.hf.jobs/v1
export HOSTED_VLLM_API_KEY=$($PY -c "from huggingface_hub import get_token; print(get_token())")
for i in {1..80}; do
  code=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $HOSTED_VLLM_API_KEY" $URL/models)
  [[ $code == 200 ]] && break
  sleep 15
done
echo "server status $code at $(date +%T)"
[[ $code == 200 ]] || exit 1
$PY heldout_forecast_check.py --host_url $URL --dataset data/jm62_sft/holdout --temperature 0.7 --n 8 \
  --models inkling-2-mini grpo-round1 grpo-round2 --out $TRAJ/jm62_grpo/check_t07
echo "all done $(date +%T)"
