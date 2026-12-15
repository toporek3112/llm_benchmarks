
### Start pinned Gemma-2b with vllm
#masters/data-science/benchmark/vllm/gemma-2b
```bash
export CUDA_VISIBLE_DEVICES=0 \
  HF_HOME="$HOME/.cache/hf-mmlu" \
  VLLM_MAX_STOP_STRINGS=11 && \
vllm serve google/gemma-2b \
  --host 127.0.0.1 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --dtype half \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.8 \
  --seed 0 \
  --generation-config vllm \
  --revision 9cf48e52b224239de00d483ec8eb84fb8d0f3a3a \
  --tokenizer-revision 9cf48e52b224239de00d483ec8eb84fb8d0f3a3a \
  --trust-remote-code
```
### IFEval - 0-shot
#masters/data-science/benchmark/ifeval 
```bash
HF_HOME="$HOME/.cache/hf-mmlu" ./capability/scripts/run_lm-eval_benchmark.sh \
  --tasks ifeval_pinned \
  --model google/gemma-2b \
  --tokenizer google/gemma-2b \
  --revision 9cf48e52b224239de00d483ec8eb84fb8d0f3a3a \
  --output-dir capability/results/ifeval/gemma-2b_002 \
  --concurrencies 8,32,64,128,256 \
  --repetitions 5 \
  --grace-seconds 60 \
  --schedule-seed 1234 \
  -- \
  --include_path capability/tasks \
  --num_fewshot 0 \
  --batch_size 1 \
  --log_samples
```
>[!done] Run for **1h 51m 21s**
### MATH-500 4-shot Minerva
#masters/data-science/benchmark/math500 
```bash
HF_HOME="$HOME/.cache/hf-mmlu" ./capability/scripts/run_lm-eval_benchmark.sh \
  --tasks minerva_math500_pinned \
  --model google/gemma-2b \
  --tokenizer google/gemma-2b \
  --revision 9cf48e52b224239de00d483ec8eb84fb8d0f3a3a \
  --output-dir capability/results/math500/gemma-2b_002 \
  --concurrencies 8,32,64,128,256 \
  --repetitions 5 \
  --grace-seconds 60 \
  --schedule-seed 1234 \
  -- \
  --include_path capability/tasks \
  --num_fewshot 4 \
  --batch_size 1 \
  --log_samples
```
>[!done] Run **1h 24m 31s**
### MMLU-Pro 5-shot
#masters/data-science/benchmark/mmlu-pro 
This one will be running for some hours and probably finish tomorrow. 
```bash
HF_HOME="$HOME/.cache/hf-mmlu" ./capability/scripts/run_lm-eval_benchmark.sh \
  --tasks mmlu_pro_pinned \
  --model google/gemma-2b \
  --tokenizer google/gemma-2b \
  --revision 9cf48e52b224239de00d483ec8eb84fb8d0f3a3a \
  --output-dir capability/results/mmlu_pro/gemma-2b_002 \
  --concurrencies 8,32,64,128,256 \
  --repetitions 5 \
  --grace-seconds 60 \
  --schedule-seed 1234 \
  -- \
  --include_path capability/tasks \
  --num_fewshot 5 \
  --batch_size 1 \
  --log_samples
```
>[!done] Run for **20h 1m 53s**

### HumanEval+
#masters/data-science/benchmark/humanevalplus 
```bash
python capability/scripts/humanevalplus_generate.py \
  --model google/gemma-2b \
  --mode base \
  --tokenizer-revision 9cf48e52b224239de00d483ec8eb84fb8d0f3a3a \
  --output-dir capability/results/humanevalplus/gemma-2b_002 \
  --concurrencies 8,32,64,128,256 \
  --repetitions 5 \
  --schedule-seed 1234 \
  --grace-seconds 60
```
>[!done] Run for **32m 43s**

Evaluate
```bash
python capability/scripts/humanevalplus_evaluate.py \
--input capability/results/humanevalplus/gemma-2b_002 \
--yes-reset
```
>[!done] Run for ** **

