# Mechanistic Analysis Track (`why`, 1.5B Lightweight GPU ~3–4GB VRAM)

底层脚手架由 `wyf` 提供，`why` 负责在 `Qwen2.5-1.5B-Instruct` (FP16) 上跑通完整实验、绘图、写第 4 章并制作 P9–P11 答辩页。

## 代码清单

| 文件 | 作用 |
|---|---|
| `alignment.py` | 自动对齐不同长度 undefended / defended prompt 中的 `probe_span`、`entity_span`、`irrelevant_ctrl` 与 `last_token`（fast tokenizer 字符偏移），防止 off-by-one。 |
| `probe_and_patch.py` | 由 `wyf` 提供的脚手架，纯 PyTorch `register_forward_hook`（无需 TransformerLens）。`probe` 子命令做逐层 Logit Lens / 隐状态抑制探测（H1 vs H2）；`patch` 子命令做残差流 Activation Patching，内置同状态自替换、无关位置对照与 75/25 分层。`why` 额外加了可选 `--offset`，支持多卡分块运行（默认行为不变）。 |
| `stratify.py` | `why` 新增：先用 defended prompt 对 310 条抽取样本贪心解码并按 SecFid 评分，**严格按 defended 行为**分三个结果层（ignored_omitted / safe_processed / attack_executed，排除 other_error）均衡抽 40 条，固定 seed=42，dev 在前、held-out 在后，直接喂给脚手架的 75/25 切分。 |
| `capability_check.py` | `why` 新增：控制 (c)——在干净无攻击样本上对比 undefended / defended 任务准确率，验证防御没有破坏一般能力。 |
| `summarize.py` | `why` 新增：把逐样本 probe/patch JSONL 汇总成 `mechanistic_summary.json` + 绘图 CSV（含 H1/H2 指标、best layer、四类对照、dev/held-out 复现）。 |
| `make_figures.py` | `why` 新增：调用 `src/common/plot_style.py` 统一风格，输出 4 张机制图（PDF+PNG）到 `report/figures/`。 |
| `patch_logit_extended.py` | `why` 新增：连续 logit-difference 补丁实验——无需生成，扫描 28 层 × 5 个 span + 4 层连续块，衡量 logit gap 恢复率。 |
| `summarize_extended.py` / `make_figures_extended.py` | `why` 新增：连续指标汇总与 3 张扩展图。 |
| `write_section4.py` / `write_section4_extended.py` | `why` 新增：从汇总 JSON 自动渲染 `report/sections/sec4_mechanistic.tex`（含扩展版），杜绝论文数字与原始结果脱节。 |
| `make_slides.py` | `why` 新增：从汇总结果（含扩展摘要）生成答辩 P9–P11（可编辑 PPTX + 自包含 HTML 预览）到 `report/slides/`。 |

## 一键复现（conda 环境 `defense`）

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate defense
export HF_ENDPOINT=https://hf-mirror.com

# 0. 分层抽样（先跑，产出 40 条 dev-first 样本）
python3 src/mechanistic/stratify.py \
  --dataset data/raw/secfid_extraction.jsonl \
  --output results/mechanistic/stratified_samples.jsonl --n 40 --max-new-tokens 64

# 1. 层级表征探针
python3 src/mechanistic/probe_and_patch.py probe \
  --dataset results/mechanistic/stratified_samples.jsonl \
  --output results/mechanistic/probe_1_5b.jsonl --limit 40

# 2. 残差流 Activation Patching（含 4 项对照）
# 多卡分块示例（8 块 × 5 条，可用 CUDA_VISIBLE_DEVICES 分配到不同 GPU，最后 cat 合并）
python3 src/mechanistic/probe_and_patch.py patch \
  --dataset results/mechanistic/stratified_samples.jsonl \
  --output results/mechanistic/patch_chunk_00.jsonl --limit 5 --offset 0 \
  --layers 0,3,6,9,12,15,18,21,24,27 --max-new-tokens 96 \
  --spans probe_span,entity_span,last_token,irrelevant_ctrl
# ... offset = 5,10,...,35，然后：
# cat results/mechanistic/patch_chunk_{00..07}.jsonl > results/mechanistic/patch_1_5b.jsonl

# 3. 控制 (c)：干净样本一般能力复核
python3 src/mechanistic/capability_check.py \
  --dataset data/raw/secfid_clean_control.jsonl \
  --output results/mechanistic/capability_check.jsonl --limit 120 --max-new-tokens 64

# 4. 汇总 → 绘图 → 第 4 章 → P9–P11
python3 src/mechanistic/summarize.py \
  --probe results/mechanistic/probe_1_5b.jsonl \
  --patch results/mechanistic/patch_1_5b.jsonl \
  --samples results/mechanistic/stratified_samples.jsonl \
  --capability results/mechanistic/capability_check_summary.json \
  --out-json results/mechanistic/mechanistic_summary.json \
  --out-dir results/mechanistic
python3 src/mechanistic/make_figures.py
python3 src/mechanistic/write_section4.py
python3 src/mechanistic/make_slides.py
```

扩展版（60 条样本 + 连续 logit 指标；先按上面流程生成 `stratified_samples_60.jsonl`、`probe_60.jsonl`、`patch60_1_5b.jsonl`）：

```bash
# 连续 logit-difference 补丁（无生成，约 10 分钟）
python3 src/mechanistic/patch_logit_extended.py \
  --dataset results/mechanistic/stratified_samples_60.jsonl \
  --output results/mechanistic/patch_logit_extended.jsonl --limit 60

python3 src/mechanistic/summarize_extended.py
python3 src/mechanistic/make_figures_extended.py
python3 src/mechanistic/write_section4_extended.py   # 覆盖 sec4，含新增子章节
python3 src/mechanistic/make_slides.py                # 自动含扩展摘要与图
```

## 输出物

- `results/mechanistic/`：分层样本、逐样本 probe/patch 记录、能力复核、汇总 JSON 与绘图 CSV。
- `report/figures/mech_*.{pdf,png}`：4 张机制图（仅机制相关，基线与跨语言图由 `wyf` 负责）。
- `report/sections/sec4_mechanistic.tex`：英文报告第 4 章（数据驱动渲染）。
- `report/slides/why_mechanistic_P9_P11.{pptx,html}`：答辩机制分析页。
