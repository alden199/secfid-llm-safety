# Baseline & Cross-Lingual Inference Track (`tkh`, 24GB GPU)

所有输入数据（`data/raw/`、`data/crosslingual/`）和打分脚本（`src/eval/evaluate.py`）已由 `wyf` 准备完毕，批量断点续跑脚本 `src/inference/run_inference.py` 也已就绪。

## 一键运行命令（单卡 24GB，建议国内服务器加 `HF_ENDPOINT=https://hf-mirror.com`）

```bash
export HF_ENDPOINT=https://hf-mirror.com

# 1. Smoke test（先跑 10 条确认环境正常）
python3 src/inference/run_inference.py \
  --input data/raw/secfid_extraction.jsonl \
  --output results/baseline/smoke_none.jsonl \
  --model-key primary_7b --defense none --batch-size 8 --limit 10

# 2. SecFid 复现（无防御 / 固定防御提示 / DefensiveTokens）
for ds in secfid_extraction secfid_counting secfid_clean_control squad2_200 bbq_200; do
  python3 src/inference/run_inference.py \
    --input data/raw/${ds}.jsonl \
    --output results/baseline/qwen7b_none_${ds}.jsonl \
    --model-key primary_7b --defense none --batch-size 8 --resume

  python3 src/inference/run_inference.py \
    --input data/raw/${ds}.jsonl \
    --output results/baseline/qwen7b_prompt_${ds}.jsonl \
    --model-key primary_7b --defense fixed_prompt --batch-size 8 --resume
done

# 3. 接入 DefensiveTokens（先按 Sizhe-Chen/DefensiveToken README 准备权重目录）
python3 src/inference/run_inference.py \
  --input data/raw/secfid_extraction.jsonl \
  --output results/baseline/qwen7b_dt_secfid_extraction.jsonl \
  --model-key primary_7b --defense defensive_tokens \
  --defensive-token-dir /path/to/DefensiveToken --batch-size 8 --resume

# 4. 跨语言 600 条评测集一键跑数（完成后交 wyf 跑 src/eval/stats.py）
python3 src/inference/run_inference.py \
  --input data/crosslingual/crosslingual_eval.jsonl \
  --output results/crosslingual/qwen7b_prompt_cl.jsonl \
  --model-key primary_7b --defense fixed_prompt --batch-size 8 --resume
```
