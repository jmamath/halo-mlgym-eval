#!/bin/zsh
# JM-62 step 4: serve base Inkling 2 Mini with the final GRPO forecaster adapter on one H200 vLLM job, run the three
# arms (base, adapter forecast, adapter forecast + choice) on seeds 301-303 with eval_runs.py, cancel the job on exit.
# Extra arguments go to eval_runs.py (e.g. --arms base). NO_ADAPTER=1 serves base Mini alone, for the base arm.
set -u
REPO=${0:A:h:h}
source $REPO/jm62/env.sh
LOGS=$REPO/$TRAJ/jm62-eval_logs
cd $REPO
mkdir -p $LOGS
echo "commit $(git rev-parse --short HEAD) $(date +%T) args: $*"
git diff > $LOGS/uncommitted_$(date +%H%M).diff
MOUNT="-v $TRAJ/jm62_grpo/vllm_adapters:/grpo:ro"
LORA="--enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules grpo-final=/grpo/grpo-final"
if [[ ${NO_ADAPTER:-0} == 1 ]]; then MOUNT=""; LORA=""; fi
JOB=$($HF jobs run --detach --name jm62-eval${NO_ADAPTER:+-base} --flavor h200 --timeout ${JM62_TIMEOUT:-4h} --expose 8000 \
  ${=MOUNT} \
  $VLLM vllm serve thinkingmachines/Inkling-2-Mini \
  --served-model-name inkling-2-mini --reasoning-parser inkling --max-model-len 131072 --no-enable-prefix-caching --port 8000 \
  ${=LORA} 2>&1 \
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
curl -s -H "Authorization: Bearer $HOSTED_VLLM_API_KEY" $URL/models | $PY -c "import json,sys; print([m['id'] for m in json.load(sys.stdin)['data']])"
$PY eval_runs.py --host_url $URL --adapter hosted_vllm/grpo-final --seeds 301 302 303 "$@"
echo "all done $(date +%T)"
