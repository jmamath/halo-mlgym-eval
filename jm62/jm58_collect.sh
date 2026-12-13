#!/bin/zsh
# JM-58 collection: 4 root episodes on the 730/243/243/244 split, each pinned to 2 CPUs, then forks of each
# root with collect.py on the same CPUs. Starts the H200 vLLM job and cancels it on exit.
set -u
REPO=${0:A:h:h}
source $REPO/jm62/env.sh
LOGS=$REPO/$TRAJ/jm58_collect_logs
FORKS_PER_ROOT=4
cd $REPO
mkdir -p $LOGS
echo "commit $(git rev-parse --short HEAD) $(date +%T)"

JOB=$($HF jobs run --detach --flavor h200 --timeout 5h --expose 8000 $VLLM vllm serve thinkingmachines/Inkling-2-Mini --served-model-name inkling-2-mini --reasoning-parser inkling --max-model-len 131072 --enable-lora --no-enable-prefix-caching --port 8000 2>&1 | grep -o 'https://[0-9a-f]*--8000' | head -1 | sed 's#https://##; s#--8000##')
echo "job: $JOB $(date +%T)"
[[ -n $JOB ]] || exit 1
trap '$HF jobs cancel $HF_NAMESPACE/$JOB; echo "job cancelled $(date +%T)"' EXIT
URL=https://$JOB--8000.hf.jobs/v1
export HOSTED_VLLM_API_KEY=$($PY -c "from huggingface_hub import get_token; print(get_token())")
for i in {1..60}; do
  code=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $HOSTED_VLLM_API_KEY" $URL/models)
  [[ $code == 200 ]] && break
  sleep 15
done
echo "server status $code at $(date +%T)"
[[ $code == 200 ]] || exit 1

tree() {
  local n=$1 first=$2 cpus="$2-$(($2 + 1))" label=jm58-r$1
  echo "root $n start on cpus $cpus $(date +%T)"
  $PY run.py --container_type docker --image_name mlgym-heldout:slim --model litellm:hosted_vllm/inkling-2-mini \
    --host_url $URL --max_steps 100 --per_instance_cost_limit 0.06 --gpus -1 --aliases_file ./dockerfiles/aliases.sh \
    --num_proposals 4 --container_cpuset $cpus --run_label $label > $LOGS/root$n.out 2>&1
  local rc=$?
  local root=$(ls -d $TRAJ/*__$label | tail -1)
  echo "root $n end exit $rc $(date +%T): $root"
  $PY collect.py $root --host_url $URL --parallel 1 --cores 2 --first_cpu $first --target $FORKS_PER_ROOT > $LOGS/collect$n.out 2>&1
  rc=$?
  echo "tree $n end exit $rc $(date +%T)"
}

tree 1 0 &
tree 2 2 &
tree 3 4 &
tree 4 6 &
wait
echo "all done $(date +%T)"
