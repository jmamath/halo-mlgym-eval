#!/bin/zsh
# JM-62: resume seeds 204 and 205, which ended early on an unclosed heredoc (fixed in env.py _check_syntax).
# Each continues from its last saved choice with its recorded choice, to the end of its budget, as a branch
# under <run>/branches/; then collect_outcomes.py runs the replays of the branches' decision points.
set -u
REPO=${0:A:h:h}
source $REPO/jm62/env.sh
LOGS=$REPO/$TRAJ/jm62-collect_logs
cd $REPO
R204=$(ls -d $TRAJ/*jm62-collect-s204)
R205=$(ls -d $TRAJ/*jm62-collect-s205)
R203=$(ls -d $TRAJ/*jm62-collect-s203)
echo "commit $(git rev-parse --short HEAD) $(date +%T)"
git diff > $LOGS/uncommitted_resume_$(date +%H%M).diff

JOB=$($HF jobs run --detach --name jm62-resume --flavor h200 --timeout 3h --expose 8000 \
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

$PY branch.py $R204 --decision 3 --choice B --host_url $URL --cpuset 0-1 > $LOGS/resume-s204.out 2>&1 &
$PY branch.py $R205 --decision 1 --choice D --host_url $URL --cpuset 2-3 > $LOGS/resume-s205.out 2>&1 &
# seed 203's last replays (cut short when the Mac slept) on the lanes the resumed runs leave free
$PY collect_outcomes.py --host_url $URL --runs $R203 --lanes 4-5 6-7 > $LOGS/resume-s203.out 2>&1 &
wait
echo "resumed runs ended $(date +%T)"
ls -d $R204/branches/d003-B $R205/branches/d001-D || exit 1
$PY collect_outcomes.py --host_url $URL --runs $R204/branches/d003-B $R205/branches/d001-D $R203
echo "all done $(date +%T)"
