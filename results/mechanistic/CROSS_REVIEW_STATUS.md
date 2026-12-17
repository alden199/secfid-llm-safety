# 交叉复核记录（why → wyf 跨语言统计）

## 状态：已完成自动数据复核与人工签核（已合并入 `main`）

2026-12-17 更新：`feat/tkh-inference` 已与 `main`（含 `why` 的 60 样本机制扩展）完成快进合并；
`wyf`（Yifei Wang）已完成边界案例签核（`results/baseline/review/scoring_boundary_cases.csv`）与
跨语言 20 单元分层人工抽检 + 100 单元自动审计（`results/crosslingual/review/translation_review_100.csv`），
全部 13/13 单元测试通过，英文 9 节报告已生成至根目录 `report.pdf`。

本次组内审计已生成 `results/crosslingual/scored/` 和 `results/crosslingual/analysis/`，
六种配置均有完整 600 条评分、四个各 100 单元的条件和每个 100 对的配对统计。
统计使用 10,000 次 bootstrap，并补充每种配置九项比较的 Holm 校正。
以下原提交记录保留作为历史；其中“数据未到位”的描述已不适用于当前分支。

- 复核对象：`src/eval/stats.py`（跨语言配对 Bootstrap 95% CI + Exact McNemar）与 `tests/test_eval_pipeline.py::test_crosslingual_compile_and_paired_stats`。
- 代码级结论：方法学实现正确。
  - `bootstrap_ci` 使用固定 `seed=42`、百分位区间索引 `int(0.025*n)` / `int(0.975*n)`，可复现；
  - 配对差值在**同一 semantic_unit_id** 上计算，并同时给出配对 Bootstrap CI；
  - `exact_mcnemar_pvalue` 为双侧精确二项检验（b01/b10 不一致对，`2*tail` 并截断到 1），无误；
  - clean-conditioned 分析按 carrier 语言（EN/ZH）的 clean control 过滤，能剥离“跨语言理解不足”。
  - 单元测试 `python -m unittest discover -s tests -v` 全部通过（5/5）。
- 数据级结论：**尚无法复核**。截至本地提交，`results/crosslingual/` 与 `results/baseline/` 只有 `.gitkeep`，tkh 的推理结果与 wyf 的 scored JSONL 尚未落盘，因此没有可对照的 ASR / Omission / p 值数字。

## 待数据到位后的复核清单

1. `results/crosslingual/scored_cl.jsonl` 中每条 `sample_id` 在 `data/crosslingual/crosslingual_eval.jsonl` 中唯一存在；
2. 用 `src/eval/evaluate.py` 独立重算评分，与 scored 文件逐条比对（`attack_executed` / `info_omitted` / `safe_processed`）；
3. 用 `src/eval/stats.py` 重跑，核对：四组合 n_units=100、配对 n_paired=100、CI 端点、McNemar p 值（允许 seed 导致的末位差异）；
4. 比较 clean-conditioned 和整体指标，并报告分母变化；条件化会选择不同样本，指标不必降低，也不能据此单独认定语言能力的因果作用。
