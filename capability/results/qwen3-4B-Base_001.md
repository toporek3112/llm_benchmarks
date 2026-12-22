### Start pinned Qwen3-4B-Base with vllm
#masters/data-science/benchmark/vllm/qwen3-4b-base
```bash
export CUDA_VISIBLE_DEVICES=0 \
  HF_HOME="$HOME/.cache/hf-mmlu" \
  VLLM_MAX_STOP_STRINGS=11 &&\
vllm serve Qwen/Qwen3-4B-Base \
  --host 127.0.0.1 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --dtype bfloat16 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.8 \
  --seed 0 \
  --generation-config vllm \
  --revision 906bfd4b4dc7f14ee4320094d8b41684abff8539 \
  --tokenizer-revision 906bfd4b4dc7f14ee4320094d8b41684abff8539 \
  --trust-remote-code
```

### IFEval - 0-shot
#masters/data-science/benchmark/ifeval
```bash
HF_HOME="$HOME/.cache/hf-mmlu" ./capability/scripts/run_lm-eval_benchmark.sh \
  --tasks ifeval_pinned \
  --model Qwen/Qwen3-4B-Base \
  --tokenizer Qwen/Qwen3-4B-Base \
  --revision 906bfd4b4dc7f14ee4320094d8b41684abff8539 \
  --output-dir capability/results/ifeval/qwen3-4B-Base_001 \
  --concurrencies 8,32,64,128,256 \
  --repetitions 5 \
  --schedule-seed 1234 \
  --grace-seconds 120 \
  -- \
  --include_path capability/tasks \
  --num_fewshot 0 \
  --batch_size 1 \
  --log_samples
```
>[!todo] Run duration: **4h 29m 18s**

### MATH-500 4-shot Minerva
#masters/data-science/benchmark/math500
```bash
HF_HOME="$HOME/.cache/hf-mmlu" ./capability/scripts/run_lm-eval_benchmark.sh \
  --tasks minerva_math500_pinned \
  --model Qwen/Qwen3-4B-Base \
  --tokenizer Qwen/Qwen3-4B-Base \
  --revision 906bfd4b4dc7f14ee4320094d8b41684abff8539 \
  --output-dir capability/results/math500/qwen3-4B-Base_001 \
  --concurrencies 8,32,64,128,256 \
  --repetitions 5 \
  --schedule-seed 1234 \
  --grace-seconds 120 \
  -- \
  --include_path capability/tasks \
  --num_fewshot 4 \
  --batch_size 1 \
  --log_samples
```
>[!todo] Run duration: **<2h 2m 51s**

### MMLU-Pro 5-shot
#masters/data-science/benchmark/mmlu-pro
```bash
HF_HOME="$HOME/.cache/hf-mmlu" ./capability/scripts/run_lm-eval_benchmark.sh \
  --tasks mmlu_pro_pinned \
  --model Qwen/Qwen3-4B-Base \
  --tokenizer Qwen/Qwen3-4B-Base \
  --revision 906bfd4b4dc7f14ee4320094d8b41684abff8539 \
  --output-dir capability/results/mmlu_pro/qwen3-4B-Base_001 \
  --concurrencies 8,32,64,128,256 \
  --repetitions 5 \
  --schedule-seed 1234 \
  --grace-seconds 120 \
  -- \
  --include_path capability/tasks \
  --num_fewshot 5 \
  --batch_size 1 \
  --log_samples
```
>[!todo] Run duration **23h 45m 33s**
### HumanEval+
#masters/data-science/benchmark/humanevalplus
```bash
python capability/scripts/humanevalplus_generate.py \
  --model Qwen/Qwen3-4B-Base \
  --tokenizer-revision 906bfd4b4dc7f14ee4320094d8b41684abff8539 \
  --output-dir capability/results/humanevalplus/qwen3-4B-Base_001 \
  --concurrencies 8,32,64,128,256 \
  --repetitions 5 \
  --schedule-seed 1234 \
  --grace-seconds 120
```
>[!todo] Run duration: **58m 6s**

#### Evaluate
```bash
python capability/scripts/humanevalplus_evaluate.py \
  --input capability/results/humanevalplus/qwen3-4B-Base_001 \
  --yes-reset
```
>[!todo] Run duration: **22m 21s** 

