#!/bin/zsh
# JM-62 step 2: one collection batch. Starts the H200 vLLM job (no adapter, prefix cache off), runs
# collect_outcomes.py with the given arguments (e.g. --seeds 201 202 203 204), and cancels the job on exit.
#   zsh jm62/jm62_collect.sh --seeds 201 202 203 204
#   zsh jm62/jm62_collect.sh --runs $TRAJ/<run>     # finish a run's replays
set -u
REPO=${0:A:h:h}
source $REPO/jm62/env.sh
LOGS=$REPO/$TRAJ/jm62-collect_logs
cd $REPO
mkdir -p $LOGS
echo "commit $(git rev-parse --short HEAD) $(date +%T) args: $*"
git diff > $LOGS/uncommitted_$(date +%H%M).diff

JOB=$($HF jobs run --detach --name jm62-collect --flavor h200 --timeout ${JM62_TIMEOUT:-3h} --expose 8000 \
  $VLLM vllm serve thinkingmachines/Inkling-2-Mini \
  --served-model-name inkling-2-mini --reasoning-parser inkling --max-model-len 131072 --no-enable-prefix-caching --port 8000 2>&1 \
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

$PY collect_outcomes.py --host_url $URL "$@"
echo "all done $(date +%T)"
