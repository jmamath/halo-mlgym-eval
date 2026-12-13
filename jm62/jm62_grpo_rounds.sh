#!/bin/zsh
# JM-62 offline GRPO rounds for the Inkling 2 Mini forecaster. Round r:
#   1. serve the current model (base Mini in round 1, else the round r-1 adapter) on an H200 vLLM job; check the
#      round r-1 adapter on the held-out seeds; sample 8 forecast replies per training prompt and score them;
#   2. train a LoRA adapter on those groups with Halo's offline GRPO on an H200 job, from the base model;
#   3. download it and convert it for vLLM.
# A last serve job checks the final adapter. Each step is skipped when its output exists, so a rerun resumes.
# The loop stops when a round's held-out pairwise accuracy (compact prompt) does not beat the best so far.
# Env: ROUNDS (3), ROTATIONS_ODD ("0 2") / ROTATIONS_EVEN ("1 3"), MAX_STEPS (unset: one epoch),
#   CUMULATIVE=1: round r trains from the base on every round's groups up to r (Halo cannot start from an adapter),
#   NO_STOP=1: keep going whatever the held-out result.
set -u
REPO=${0:A:h:h}
source $REPO/jm62/env.sh
HALO=${HALO_DIR:?set HALO_DIR to your checkout of the Halo fork}
RECIPE=offline-grpo-inkling2-mini-1gpu-lora-mlgym-forecast.yaml
ROUNDS=${ROUNDS:-3}
PROMPTS=data/jm62_sft/holdout  # forecast prompts with measured scores, from build_forecast_sft.py
G=data/jm62_grpo
A=$TRAJ/jm62_grpo
BEST=0.633  # base Mini's held-out pairwise accuracy on the compact prompt
cd $REPO
mkdir -p $A/vllm_adapters $A/check $A/halo
echo "commit $(git rev-parse --short HEAD) $(date +%T)"
export HOSTED_VLLM_API_KEY=$($PY -c "from huggingface_hub import get_token; print(get_token())")

model_of() { (( $1 == 0 )) && echo inkling-2-mini || echo grpo-round$1; }
rotations_of() { (( $1 % 2 )) && echo ${ROTATIONS_ODD:-0 2} || echo ${ROTATIONS_EVEN:-1 3}; }

wait_job() {  # wait_job <id>: until the job ends; fails unless it completed
  local stage
  while true; do
    stage=$($HF jobs inspect $1 2>/dev/null | grep -o "'stage': '[A-Z_]*'" | head -1 | cut -d"'" -f4)
    case $stage in
      COMPLETED) return 0 ;;
      ERROR|CANCELED|DELETED) echo "job $1 ended $stage $(date +%T)"; return 1 ;;
    esac
    sleep 60
  done
}

serve_round() {  # serve_round <r>: serve model r-1; check it if r > 1; sample round r's groups if r <= ROUNDS
  local r=$1 prev=$(( $1 - 1 )) model need_check=0 need_sample=0 job url code
  model=$(model_of $prev)
  (( prev > 0 )) && [[ ! -f $A/check/round$prev/summary.json ]] && need_check=1
  (( r <= ROUNDS )) && [[ ! -f $G/round$r/train/train.jsonl ]] && need_sample=1
  (( need_check + need_sample == 0 )) && return 0
  local lora=()
  (( prev > 0 )) && lora=(--enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules $model=/adapters/$model)
  job=$($HF jobs run --detach --name jm62-grpo-serve-$r --flavor h200 --timeout 1h --expose 8000 \
    -v $A/vllm_adapters:/adapters:ro \
    $VLLM vllm serve thinkingmachines/Inkling-2-Mini --served-model-name inkling-2-mini --reasoning-parser inkling \
    --max-model-len 131072 --no-enable-prefix-caching --port 8000 $lora 2>&1 \
    | grep -o 'https://[0-9a-f]*--8000' | head -1 | sed 's#https://##; s#--8000##')
  echo "round $r serve job: $job ($model) $(date +%T)"
  [[ -n $job ]] || return 1
  url=https://$job--8000.hf.jobs/v1
  for i in {1..80}; do
    code=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $HOSTED_VLLM_API_KEY" $url/models)
    [[ $code == 200 ]] && break
    sleep 15
  done
  echo "server status $code at $(date +%T)"
  local ok=1
  if [[ $code == 200 ]]; then
    ok=0
    if (( need_check )); then
      $PY heldout_forecast_check.py --host_url $url --dataset $PROMPTS --models $model --out $A/check/round$prev || ok=1
    fi
    if (( need_sample && ok == 0 )); then
      $PY sample_forecast_grpo.py --host_url $url --model $model --train $PROMPTS --rotations $(rotations_of $r) \
        --seed $r --out $G/round$r || ok=1
    fi
  fi
  $HF jobs cancel $HF_NAMESPACE/$job; echo "serve job cancelled $(date +%T)"
  return $ok
}

train_round() {  # train_round <r>: offline GRPO on round r's groups, then the adapter converted for vLLM
  local r=$1 job ckpt out=jm62-grpo/round$1 data=$G/round$1/train
  [[ -d $A/vllm_adapters/grpo-round$r ]] && return 0
  if [[ ${CUMULATIVE:-0} == 1 ]]; then
    data=$G/round$r/train_cumulative
    mkdir -p $data && cat $(seq -f "$G/round%g/train/train.jsonl" 1 $r) > $data/train.jsonl
    echo "round $r trains on $(wc -l < $data/train.jsonl | tr -d ' ') groups from rounds 1-$r"
  fi
  if [[ ! -f $A/halo/round$r/done ]]; then
    job=$($HF jobs run --detach --name jm62-grpo-train-$r --flavor h200 --timeout 2h --secrets HF_TOKEN \
      -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      -v $REPO/$data:/data:ro -v $HALO/examples/grpo/offline/inkling2:/configs:ro \
      -v $HALO_OUTPUTS:/outputs $HALO_IMAGE -- \
      halo launch grpo/offline /configs/$RECIPE --output_dir=/outputs/$out ${MAX_STEPS:+--max_steps=$MAX_STEPS} 2>&1 \
      | grep -o '[0-9a-f]\{24\}' | head -1)
    echo "round $r train job: $job $(date +%T)"
    [[ -n $job ]] || return 1
    wait_job $job || return 1
    mkdir -p $A/halo/round$r && touch $A/halo/round$r/done
    echo "round $r trained $(date +%T)"
  fi
  ckpt=$($HF buckets ls $HALO_OUTPUTS/$out 2>/dev/null | grep -o "$out/checkpoint-[0-9]*" | sort -t- -k3 -n | tail -1)
  [[ -n $ckpt ]] || { echo "no checkpoint under $out"; return 1; }
  for f in adapter_config.json adapter_model.safetensors; do
    $HF buckets cp $HALO_OUTPUTS/$ckpt/$f $A/halo/round$r/$f >/dev/null 2>&1 || return 1
  done
  $HF buckets cp $HALO_OUTPUTS/$out/log/run.log $A/halo/round$r/run.log >/dev/null 2>&1
  $PY convert_adapter.py $A/halo/round$r $A/vllm_adapters/grpo-round$r 2>&1 | grep -v PyTorch | tail -1
}

accuracy_of() {  # accuracy_of <r>: held-out pairwise accuracy of round r's adapter on the compact prompt
  $PY -c "import json,sys; s=json.load(open(sys.argv[1])); print(s[sys.argv[2] + ' | compact_prompt']['pairwise_accuracy'])" \
    $A/check/round$1/summary.json grpo-round$1
}

for r in $(seq 1 $ROUNDS); do
  serve_round $r || { echo "round $r serving failed"; exit 1; }
  if (( r > 1 )); then
    acc=$(accuracy_of $(( r - 1 )))
    echo "round $(( r - 1 )) held-out pairwise accuracy $acc (best so far $BEST)"
    if (( acc <= BEST )) && [[ ${NO_STOP:-0} != 1 ]]; then echo "no gain: stopping"; exit 0; fi
    (( acc > BEST )) && BEST=$acc
  fi
  train_round $r || { echo "round $r training failed"; exit 1; }
done
serve_round $(( ROUNDS + 1 )) || { echo "final check failed"; exit 1; }
echo "round $ROUNDS held-out pairwise accuracy $(accuracy_of $ROUNDS) (best before $BEST)"
echo "all done $(date +%T)"
