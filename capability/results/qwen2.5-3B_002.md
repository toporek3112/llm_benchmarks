### Start pinned Qwen2.5-3B with vllm
#masters/data-science/benchmark/vllm/qwen2_5-3b
```bash
export CUDA_VISIBLE_DEVICES=0 \
	HF_HOME="$HOME/.cache/hf-mmlu" \
	VLLM_MAX_STOP_STRINGS=11 &&\
vllm serve Qwen/Qwen2.5-3B \
  --host 127.0.0.1 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --dtype bfloat16 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.8 \
  --seed 0 \
  --generation-config vllm \
  --revision 3aab1f1954e9cc14eb9509a215f9e5ca08227a9b \
  --tokenizer-revision 3aab1f1954e9cc14eb9509a215f9e5ca08227a9b \
  --trust-remote-code
```
### IFEval - 0-shot
#masters/data-science/benchmark/ifeval 
```bash
HF_HOME="$HOME/.cache/hf-mmlu" ./capability/scripts/run_lm-eval_benchmark.sh \
  --tasks ifeval_pinned \
  --model Qwen/Qwen2.5-3B \
  --tokenizer Qwen/Qwen2.5-3B \
  --revision 3aab1f1954e9cc14eb9509a215f9e5ca08227a9b \
  --output-dir capability/results/ifeval/qwen2.5-3B_002 \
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
>[!done] Run for **3h 1m 38s**
### MATH-500 4-shot Minerva
#masters/data-science/benchmark/math500 
```bash
HF_HOME="$HOME/.cache/hf-mmlu" ./capability/scripts/run_lm-eval_benchmark.sh \
  --tasks minerva_math500_pinned \
  --model Qwen/Qwen2.5-3B \
  --tokenizer Qwen/Qwen2.5-3B \
  --revision 3aab1f1954e9cc14eb9509a215f9e5ca08227a9b \
  --output-dir capability/results/math500/qwen2.5-3B_002 \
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
>[!done] Run for **1h 48m 34s**
### MMLU-Pro 5-shot
#masters/data-science/benchmark/mmlu-pro 
```bash
HF_HOME="$HOME/.cache/hf-mmlu" ./capability/scripts/run_lm-eval_benchmark.sh \
  --tasks mmlu_pro_pinned \
  --model Qwen/Qwen2.5-3B \
  --tokenizer Qwen/Qwen2.5-3B \
  --revision 3aab1f1954e9cc14eb9509a215f9e5ca08227a9b \
  --output-dir capability/results/mmlu_pro/qwen2.5-3B_002 \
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
>[!done] Run for **18h 12m 58s**

### HumanEval+
#masters/data-science/benchmark/humanevalplus 
```bash
python capability/scripts/humanevalplus_generate.py \
	--model Qwen/Qwen2.5-3B \
  --tokenizer-revision 3aab1f1954e9cc14eb9509a215f9e5ca08227a9b \
	--output-dir capability/results/humanevalplus/qwen2.5-3B_002 \
	--concurrencies 8,32,64,128,256 \
	--repetitions 5 \
  --schedule-seed 1234 \
	--grace-seconds 120
```
>[!done] Run for **55m 53s**
	
Evaluate
```bash
python capability/scripts/humanevalplus_evaluate.py \
--input capability/results/humanevalplus/qwen2.5-3B_002 \
--yes-reset
```
>[!done] Run for **21m 15s**
