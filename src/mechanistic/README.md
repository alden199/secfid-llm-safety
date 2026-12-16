# Mechanistic Analysis Track (`why`, 1.5B Lightweight GPU ~3–4GB VRAM)

已由 `wyf` 铺平底层代码：
- `alignment.py`：自动对齐不同长度的 undefended / defended prompt 中的 `probe_span`、`entity_span`、`irrelevant_ctrl` 和 `last_token`；
- `probe_and_patch.py`：纯 PyTorch `register_forward_hook` 实现（无需 TransformerLens），内置逐层 Logit Lens / 隐状态抑制探测（H1 vs H2）以及带 4 项对照（同状态自替换、无关位置对照、一般能力复核、75%/25% 留出集）的 Activation Patching。

## 一键运行命令（`Qwen2.5-1.5B-Instruct` FP16，普通独显 / 16GB Mac / 免费 Colab T4 均可）

```bash
export HF_ENDPOINT=https://hf-mirror.com

# 1. 层级表征探针（H1: probe 抑制 vs H2: Logit Lens 目标实体可读性）
python3 src/mechanistic/probe_and_patch.py probe \
  --dataset data/raw/secfid_extraction.jsonl \
  --output results/mechanistic/probe_1_5b.jsonl \
  --limit 40

# 2. Residual-stream Activation Patching（含同状态自替换 + 无关位置对照 + 75/25 留出集）
python3 src/mechanistic/probe_and_patch.py patch \
  --dataset data/raw/secfid_extraction.jsonl \
  --output results/mechanistic/patch_1_5b.jsonl \
  --limit 40 \
  --spans probe_span,entity_span,last_token,irrelevant_ctrl
```

画图请调用 `src/common/plot_style.py` 保持与全组 NeurIPS 论文风格一致；基线与跨语言图表由 `wyf` 负责，`why` 只需绘制机制分析相关图表并撰写 `report/sections/sec4_mechanistic.tex`。
