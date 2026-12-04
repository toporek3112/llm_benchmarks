#!/usr/bin/env bash
set -euo pipefail

# Run pinned lm-evaluation-harness tasks against an already-running vLLM server.
# Invoke from the llm_benchmarks repository root.
# Options after '--' are forwarded unchanged to lm-eval.

usage() {
  cat <<'USAGE'
Usage:
  run_lm-eval_benchmark.sh --tasks TASK --model MODEL --output-dir DIR [options] -- [lm-eval options]

Required:
  --tasks TASK                 e.g. mmlu_pro, ifeval_pinned, minerva_math500
  --model MODEL                exact name returned by vLLM /v1/models (curl -fsS http://localhost:8000/v1/models)
  --output-dir DIR             dedicated directory per benchmark and model

Model/API:
  --tokenizer ID               default: --model
  --revision SHA               tokenizer revision used by lm-eval (NOT vLLM weights)
  --tokenizer-revision SHA     alias for --revision
  --base-url URL               default: http://127.0.0.1:8000/v1/completions
  --max-length N               default: 4096
  --client-seed N              default: 1234
  --tokenizer-backend NAME     default: huggingface
  --tokenized-requests BOOL    default: False
  --model-args KEY=VAL,...     additional lm-eval model arguments

Runs:
  --concurrencies 8,32,64,128,256   default: 8,32,64,128,256
  --repetitions N                   number of runs per concurrency (default: 5)
  --schedule-seed N                 randomized block order only (default: 1234)
  --grace-seconds N                 wait between executed runs (default: 0)
  --resume                          skip valid completed runs; retry unfinished runs
  --overwrite                       rerun the saved grid, archiving existing runs
  --dry-run                         display commands without executing or writing files

Each repetition shuffles all concurrencies independently. By default the output
root must be new. To resume or overwrite, repeat the original invocation with
one of those flags. Requires Bash and GNU utilities; actual execution also
needs lm-eval, jq and flock.

Everything after '--' is passed to lm-eval, e.g.:
  -- 
  --include_path capability/tasks 
  --num_fewshot 5 
  --batch_size 1
  --log_samples

Outputs:
  DIR/c<concurrency>/run-<number>/   command.txt, run.log, date.txt, time.txt,
                                     and lm-eval outputs
  DIR/run_windows.tsv                per-run timestamps for Prometheus
  DIR/run_schedule.tsv               randomized order saved before execution

The timestamps in run_windows.tsv use UTC ISO-8601 and Unix epoch seconds
(with millisecond precision). Start/end delimit the complete lm-eval CLI process,
including setup, result writing and output validation, but EXCLUDE inter-run grace.
Do not query the Prometheus metrics for a run until its status is 'completed'.

IMPORTANT: vLLM is started separately. --revision pins only the local tokenizer.
USAGE
}

fail() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 2
}

reject_symlinks() {
  local path=$1
  while [[ $path != / && -n $path ]]; do
    [[ ! -L $path ]] || fail "Refusing symlink: $path"
    path=${path%/*}
  done
}

# The pinned harness writes one sample file per configured leaf task, not group.
has_result_file() {
  local -a results samples task_names
  local timestamp model_directory task_name sample_file

  mapfile -d '' -t results < <(find "$1" -type f -name 'results_*.json' -print0)
  (( ${#results[@]} == 1 )) || return 1

  jq -e -s 'length == 1
    and (.[0].results | type == "object" and length > 0)
    and (.[0].configs | type == "object" and length > 0)' "${results[0]}" >/dev/null 2>&1 || return 1

  timestamp=${results[0]##*/results_}
  timestamp=${timestamp%.json}
  model_directory=$(dirname "${results[0]}")

  # Group summaries in .results do not have their own sample files.
  mapfile -t task_names < <(jq -r '.configs | keys[]' "${results[0]}")
  mapfile -d '' -t samples < <(find "$model_directory" -maxdepth 1 -type f \
    -name "samples_*_${timestamp}.jsonl" -print0)
  (( ${#samples[@]} == ${#task_names[@]} )) || return 1

  for task_name in "${task_names[@]}"; do
    sample_file="$model_directory/samples_${task_name}_${timestamp}.jsonl"
    [[ -s $sample_file && ! -L $sample_file ]] || return 1
    jq -e -s 'length > 0 and all(.[]; type == "object")' "$sample_file" >/dev/null 2>&1 || return 1
  done
}

# Write UTC and Unix timestamps derived from the SAME clock reading.
# Returns e.g. 2026-11-23T14:05:04.123Z and 1795442704.123.
timestamp_from_ns() {
  local ns=$1
  local epoch_s=$((ns / 1000000000))
  local millis=$(((ns % 1000000000) / 1000000))
  printf -v timestamp_epoch_s '%s.%03d' "$epoch_s" "$millis"
  timestamp_utc=$(date -u -d "@$timestamp_epoch_s" +'%Y-%m-%dT%H:%M:%S.%3NZ')
}

# Append one finished run in execution order.
append_time_index() {
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$tasks" "$model" "$concurrency" "$repetition" "$status" "$exit_code" \
    "$started_utc" "$finished_utc" "$start_epoch_s" "$end_epoch_s" \
    "$elapsed_seconds" "$output" >> "$time_index"
}

tasks=''
model=''
tokenizer=''
revision=''
output_dir=''
base_url='http://127.0.0.1:8000/v1/completions'
max_length=4096
client_seed=1234
tokenizer_backend='huggingface'
tokenized_requests='False'
extra_model_args=''
concurrencies='8,32,64,128,256'
repetitions=5
schedule_seed=1234
grace_seconds=0
dry_run=false
resume=false
overwrite=false
harness_args=()

while (( $# )); do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --dry-run) dry_run=true; shift; continue ;;
    --resume) resume=true; shift; continue ;;
    --overwrite) overwrite=true; shift; continue ;;
    --) shift; harness_args=("$@"); break ;;
  esac

  (( $# >= 2 )) || fail "Missing value for $1"
  option=$1
  value=$2
  shift 2

  case "$option" in
    --tasks) tasks=$value ;;
    --model) model=$value ;;
    --tokenizer) tokenizer=$value ;;
    --revision|--tokenizer-revision) revision=$value ;;
    --base-url) base_url=$value ;;
    --max-length) max_length=$value ;;
    --client-seed) client_seed=$value ;;
    --tokenizer-backend) tokenizer_backend=$value ;;
    --tokenized-requests) tokenized_requests=$value ;;
    --model-args) extra_model_args=$value ;;
    --concurrencies) concurrencies=$value ;;
    --repetitions) repetitions=$value ;;
    --grace-seconds) grace_seconds=$value ;;
    --schedule-seed) schedule_seed=$value ;;
    --output-dir) output_dir=$value ;;
    *) fail "Unknown option: $option (put native lm-eval options after --)" ;;
  esac
done

[[ -n $tasks && -n $model && -n $output_dir ]] || fail '--tasks, --model and --output-dir are required'
tokenizer=${tokenizer:-$model}

[[ $base_url == http://* || $base_url == https://* ]] || fail '--base-url must be an unescaped HTTP(S) URL'
[[ $max_length =~ ^[1-9][0-9]*$ ]] || fail '--max-length must be positive'
[[ $client_seed =~ ^[0-9]+$ ]] || fail '--client-seed must be non-negative'
[[ $tokenized_requests == True || $tokenized_requests == False ]] || fail '--tokenized-requests must be True or False'
[[ $grace_seconds =~ ^(0|[1-9][0-9]*)$ ]] || fail '--grace-seconds must be a non-negative integer'

for value in "$tasks" "$model" "$tokenizer" "$revision" "$base_url" "$tokenizer_backend"; do
  [[ $value != *','* ]] || fail 'Comma in model argument is unsupported'
  [[ $value != *$'\n'* && $value != *$'\t'* ]] || fail 'Newlines and tabs in parameters are unsupported'
done
[[ $output_dir != *$'\n'* && $output_dir != *$'\t'* ]] || fail 'Newlines and tabs in output directory are unsupported'

if [[ -n $extra_model_args ]] && [[ ,$extra_model_args =~ ,(model|base_url|tokenizer|revision|tokenizer_backend|tokenized_requests|max_length|num_concurrent|seed)= ]]; then
  fail '--model-args must not override a dedicated flag'
fi
for option in "${harness_args[@]}"; do
  case "$option" in
    --model|--model=*|--model_args|--model_args=*|--tasks|--tasks=*|--output_path|--output_path=*)
      fail "Option $option is managed by the wrapper; do not repeat after --" ;;
  esac
done
[[ $schedule_seed =~ ^(0|[1-9][0-9]*)$ && ${#schedule_seed} -le 10 && $schedule_seed -le 2147483647 ]] || fail '--schedule-seed must be an integer from 0 to 2147483647'
[[ $repetitions =~ ^[1-9][0-9]*$ && ${#repetitions} -le 10 && $repetitions -le 2147483647 ]] || fail '--repetitions must be an integer from 1 to 2147483647'
[[ $concurrencies =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] || fail '--concurrencies must be a comma-separated list of positive integers'
IFS=, read -r -a concurrency_values <<< "$concurrencies"
declare -A seen_concurrencies=()
for concurrency in "${concurrency_values[@]}"; do
  [[ ! -v seen_concurrencies[$concurrency] ]] || fail "Duplicate concurrency: $concurrency"
  seen_concurrencies[$concurrency]=1
done
(( ${#concurrency_values[@]} <= 32768 )) || fail 'Expected at most 32768 concurrency settings'
mapfile -t concurrency_values < <(printf '%s\n' "${concurrency_values[@]}" | sort -n)

output_dir=$(realpath -ms -- "$output_dir")
reject_symlinks "$output_dir"
! "$resume" || ! "$overwrite" || fail '--resume and --overwrite are mutually exclusive'
if "$resume" || "$overwrite"; then
  [[ -d $output_dir ]] || fail "Campaign does not exist: $output_dir"
else
  [[ ! -e $output_dir ]] || fail "Campaign output already exists: $output_dir. Use --resume, --overwrite, or a new --output-dir."
fi

build_schedule() {
  local RANDOM=$schedule_seed
  local repetition concurrency i j value limit temporary
  local -a order
  schedule=()
  # A fresh Fisher-Yates shuffle per block; rejection avoids modulo bias.
  for ((repetition=1; repetition<=repetitions; repetition++)); do
    order=("${concurrency_values[@]}")
    for ((i=${#order[@]}-1; i>0; i--)); do
      limit=$((32768 / (i + 1) * (i + 1)))
      while :; do value=$RANDOM; (( value < limit )) && break; done
      j=$((value % (i + 1)))
      temporary=${order[i]}; order[i]=${order[j]}; order[j]=$temporary
    done
    for concurrency in "${order[@]}"; do
      schedule+=("$concurrency"$'\t'"$repetition"$'\t'"$output_dir/c$concurrency/run-$repetition")
    done
  done
}

model_args="model=${model},base_url=${base_url},tokenizer=${tokenizer}"
[[ -z $revision ]] || model_args+=",revision=${revision}"
model_args+=",tokenizer_backend=${tokenizer_backend},tokenized_requests=${tokenized_requests},max_length=${max_length}"

# This is a Bash runner: no Python interpreter or helper is involved.
make_command() {
  run_model_args="${model_args},num_concurrent=${concurrency},seed=${client_seed}"
  [[ -z $extra_model_args ]] || run_model_args+=",${extra_model_args}"
  command=(lm-eval run --model local-completions --model_args "$run_model_args"
    --tasks "$tasks" --output_path "$output" "${harness_args[@]}")
}

schedule_file="$output_dir/run_schedule.tsv"
schedule_header=$'planned_sequence\tschedule_seed\tconcurrency\trepetition\toutput_dir'
index_header=$'tasks\tmodel\tconcurrency\trepetition\tstatus\texit_code\tstarted_utc\tfinished_utc\tstart_epoch_s\tend_epoch_s\telapsed_seconds\toutput_dir'
time_index="$output_dir/run_windows.tsv"
schedule_signature() {
  { printf '%s\0' v1 "$PWD" "$output_dir" "$tasks" "$model_args" "$extra_model_args" "$client_seed" \
      "$schedule_seed" "$repetitions" "$grace_seconds" "${concurrency_values[*]}" "${harness_args[@]}"
    cat -- "$schedule_file"
  } | sha256sum | cut -d ' ' -f1
}

if ! "$dry_run"; then
  for executable in lm-eval jq flock; do command -v "$executable" >/dev/null || fail "$executable is required on PATH"; done
  if ! "$resume" && ! "$overwrite"; then
    mkdir -p -- "${output_dir%/*}/"
    mkdir -- "$output_dir"
  fi
  # Lock the campaign directory itself; the lm-eval child inherits the fd.
  exec {campaign_lock}<"$output_dir"
  flock -n "$campaign_lock" || fail "Campaign is already running: $output_dir"
fi

declare -A last_status=() last_start=()
if "$resume" || "$overwrite"; then
  for path in "$schedule_file" "$schedule_file.sha256" "$time_index"; do
    [[ -f $path && ! -L $path ]] || fail "Missing or unsafe campaign file: $path"
  done
  [[ $(schedule_signature) == "$(< "$schedule_file.sha256")" ]] || fail 'Saved schedule or invocation differs; use the original options'
  IFS= read -r header < "$time_index"
  [[ $header == "$index_header" ]] || fail "Unexpected timing header: $time_index"
  mapfile -t saved_schedule < "$schedule_file"
  schedule=()
  for row in "${saved_schedule[@]:1}"; do
    schedule+=("${row#*$'\t'*$'\t'}")
  done
  while IFS=$'\t' read -r _ _ c r state _ start _; do
    if [[ $c =~ ^[1-9][0-9]*$ && $r =~ ^[1-9][0-9]*$ ]]; then
      last_status[$c:$r]=$state
      last_start[$c:$r]=$start
    fi
  done < "$time_index"
else
  build_schedule
  if ! "$dry_run"; then
    printf '%s\n' "$index_header" > "$time_index"
    {
      printf '%s\n' "$schedule_header"
      for ((i=0; i<${#schedule[@]}; i++)); do
        printf '%s\t%s\t%s\n' "$((i + 1))" "$schedule_seed" "${schedule[i]}"
      done
    } > "$schedule_file"
    schedule_signature > "$schedule_file.sha256"
  fi
fi

previous_executed=false
for ((i=0; i<${#schedule[@]}; i++)); do
  IFS=$'\t' read -r concurrency repetition output <<< "${schedule[i]}"
  make_command
  printf -v printable_command '%q ' "${command[@]}"
  printable_command=${printable_command% }

  if "$dry_run"; then
    printf '%s\n' "$printable_command"
    continue
  fi

  reject_symlinks "$output"
  if "$resume" && [[ ${last_status[$concurrency:$repetition]:-} == completed ]]; then
    [[ -f $output/command.txt && ! -L $output/command.txt && $(< "$output/command.txt") == "$printable_command" ]] \
      && [[ -f $output/date.txt && ! -L $output/date.txt ]] \
      && grep -Fxq "started_utc=${last_start[$concurrency:$repetition]}" "$output/date.txt" \
      && has_result_file "$output" || fail "Completed run has missing or invalid artifacts: $output"
    printf 'SKIP completed concurrency=%s repetition=%s\n' "$concurrency" "$repetition"
    continue
  fi
  if [[ -e $output ]]; then
    [[ -d $output ]] && { "$resume" || "$overwrite"; } || fail "Unexpected run path: $output"
    archive_root="$output_dir/.replaced/c$concurrency"
    reject_symlinks "$archive_root"
    mkdir -p -- "$archive_root"
    archive=$(mktemp -d "$archive_root/run-$repetition.XXXXXX")
    mv -- "$output" "$archive/"
    printf 'ARCHIVED %s\n' "$archive"
  fi

  # Pause between runs, outside the measured window.
  if "$previous_executed" && (( grace_seconds > 0 )); then
    printf 'GRACE waiting %ss before concurrency=%s repetition=%s\n' \
      "$grace_seconds" "$concurrency" "$repetition"
    sleep "$grace_seconds"
  fi

  mkdir -p -- "${output%/*}"
  mkdir -- "$output"
  printf '%s\n' "$printable_command" > "$output/command.txt"

  start_ns=$(date +%s%N)
  timestamp_from_ns "$start_ns"
  started_utc=$timestamp_utc
  start_epoch_s=$timestamp_epoch_s
  printf 'started_utc=%s\nstart_epoch_s=%s\n' "$started_utc" "$start_epoch_s" > "$output/date.txt"
  printf 'START concurrency=%s repetition=%s UTC=%s\n' "$concurrency" "$repetition" "$started_utc"

  # pipefail propagates a harness error even though output is piped to tee.
  if "${command[@]}" 2>&1 | tee -- "$output/run.log"; then
    exit_code=0
  else
    exit_code=$?
  fi

  # Exit code 0 without complete saved artifacts is not a successful benchmark.
  if (( exit_code == 0 )) && ! has_result_file "$output"; then
    printf 'ERROR: lm-eval exited 0 but results/sample artifact validation failed: %s\n' "$output" \
      | tee -a "$output/run.log" >&2
    exit_code=1
  fi

  end_ns=$(date +%s%N)
  timestamp_from_ns "$end_ns"
  finished_utc=$timestamp_utc
  end_epoch_s=$timestamp_epoch_s
  elapsed_ns=$((end_ns - start_ns))
  printf -v elapsed_seconds '%d.%03d' \
    "$((elapsed_ns / 1000000000))" "$(((elapsed_ns % 1000000000) / 1000000))"
  status=completed
  (( exit_code == 0 )) || status=failed

  {
    printf 'finished_utc=%s\n' "$finished_utc"
    printf 'end_epoch_s=%s\n' "$end_epoch_s"
    printf 'elapsed_seconds=%s\n' "$elapsed_seconds"
    printf 'status=%s\n' "$status"
    printf 'exit_code=%s\n' "$exit_code"
    printf 'grace_seconds=%s\n' "$grace_seconds"
  } >> "$output/date.txt"
  printf '%s\n' "$elapsed_seconds" > "$output/time.txt"
  append_time_index
  previous_executed=true

  if (( exit_code != 0 )); then
    printf 'FAILED concurrency=%s repetition=%s exit_code=%s (output retained: %s)\n' \
      "$concurrency" "$repetition" "$exit_code" "$output" >&2
    exit "$exit_code"
  fi

  printf 'COMPLETED concurrency=%s repetition=%s elapsed=%ss\n' \
    "$concurrency" "$repetition" "$elapsed_seconds"
done
