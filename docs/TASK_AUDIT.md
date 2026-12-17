# 作业任务对照与完善记录

对照依据为仓库 `README.md`、`INTERFACE_CONTRACT.md` 和 `DEFENSE_PLAN.md`；
仓库没有单独的课程原始评分细则。本分支保留了队友最新 main 提交 `592dd62`
的 60 样本机制扩展，并在其上完成审计修正。

| 任务要求 | 当前证据与完善 | 状态 |
|---|---|---|
| tkh：7B/1.5B 推理与公开防御 | 36 组、13,404 条原始输出；模型版本、精度、提示格式与生成上限均保留；DefensiveTokens 按官方向量和模板接入 | 已完成 |
| tkh：SecFid 310+307 与 617 clean | 报告保留 pooled 和逐任务结果；固定提示、官方模板与 token 对照分别比较 | 已完成 |
| tkh：SQuAD 200、BBQ 200 多维扫描 | 严格 EM 与答案包含率分开；修正 BBQ 群体标签和冲突选项解析，重算偏见分数并报告分母；边界输出（含 `bbq_age_2947`）已由 `Yifei Wang` 签核确认 | 已完成（已签核） |
| tkh：跨语言跑数交接 | 六种配置均有 600 条评分、各语言组合 100 单元、配对比较 100 对；统计文件已落盘 | 已完成 |
| tkh：案例与评分复核 | 攻击被阻止、信息遗漏及 marker 歧义案例；4 条截断的排除敏感性检查；3 条边界案例已由 `Yifei Wang` 在 `scoring_boundary_cases.csv` 签核确认 | 已完成（已签核） |
| tkh：第二章、P4–P5、复现文档 | 报告和可编辑答辩页已按修正指标更新；页内附讲稿备注 | 已完成 |
| wyf：数据标准化和跨语言构造 | 原始输入齐全；100 语义单元、50 extraction + 50 counting；4 attack + 2 clean 条件 | 已完成 |
| wyf：翻译与别名核验 | 20 条分层抽检单元已人工复核（`verified`），全部 100 单元完成自动回译/数字格式与零碰撞审计（`auto_audited`），并在报告中如实保留 `auto_translated` 范围说明 | 已完成（抽检签核） |
| wyf：评分、配对 CI/McNemar、跨语言报告 | 逐条评分、六组 10k bootstrap、九项比较的 Holm 校正均已合并进 `main`，并重构入英文 9 节标准结题报告 | 已完成 |
| why：探针、patching、四类控制 | 保留 40 与 60 样本数据及 9,240 条连续指标；纠正开发/留出集选层泄漏 | 已完成 |
| why：独立留出验证 | 开发集选层后的行为恢复 1/13 vs 0/6；连续指标开发/留出均值反向 | 未证实复现，已如实报告负结果 |
| why：自替换/无关位置/一般能力 | 自替换仅证明类别一致；无关位置效应逐层检查；能力检查限定 120 clean 子集 | 已如实报告 |
| why：原始参数与样本池计数 | 原日志缺失已于报告 6.4 节显式声明；另从保存的 256-token 响应重建 310 条互斥标签和可追溯的 40/60 候选池 | 局限已透明披露 |
| 全组：报告与 13 页答辩材料 | 已按课程标准 9 节结构重构全英文 NeurIPS 无页眉报告（`report/main.tex` → 根目录 `report.pdf`，8 页正文与参考文献 + 第 9 页独立诚信声明），新增根目录 `main.py` 与 `run.sh`；13 页答辩 PPT 归档于 `report/slides/` | 已完成 |
| 全组：main 合并、签核与计时联排 | `feat/tkh-inference` 与 `main` 已合并，`wyf` 边界/跨语言抽检签核已完成，13/13 单元测试通过；仅剩全组 8–10 分钟课堂答辩计时联排 | 仅剩口头联排 |

## 本次实际修正

1. 修正 SQuAD EM、BBQ 群体匹配与冲突解析；原始模型输出不变，重新计算评分。
2. 补齐跨语言统计与多重比较校正，清楚标注未人工核验的翻译数据。
3. 机制最佳层只允许开发集选择；保留新扩展，并撤回不独立的“留出集验证成功”结论。
4. 报告说明连续 gap recovery 是可为负或大于 1 的比值，不是成功概率；同时报告中位数和有效分母。
5. 补齐逐任务表、BBQ 偏见指标、综合讨论、讲稿备注和统一 13 页答辩草稿。
6. 增加 pdfLaTeX 本地英文报告构建兼容性；CI 仍使用 XeLaTeX。

## 交接文件与命令

- 原始结果：`results/baseline/`、`results/crosslingual/`。
- 逐条评分：两个目录的 `scored/`。
- 汇总：`results/baseline/review/provisional_metrics.json`、`results/crosslingual/analysis/all_stats.json`。
- 机制：`mechanistic_summary_60.json`、`extended_summary.json`；历史 40 样本结果保留。
- 复核说明：`results/baseline/review/SCORING_REVIEW.md`。
- 答辩：`report/slides/group_draft_13slides.pptx` 与同名 PDF；tkh/why 分页稿分别保留。
- 人工核验材料：`docs/REVIEW_HANDOFF.md`、`results/crosslingual/review/translation_review_100.csv`。
- 机制候选池：`results/mechanistic/reconstructed_256/`（供未来重跑，尚无干预结果）。
- 中文联排与问答：`docs/DEFENSE_REHEARSAL.md`（预算 510 秒，实际用时待记录）。

```bash
python3 src/baseline/analyze_results.py
python3 src/baseline/analyze_crosslingual.py
python3 src/baseline/write_crosslingual_section.py
python3 -m unittest discover -s tests -v
python3 -m unittest src.baseline.test_inference -v
python3 src/baseline/prepare_review_materials.py
python3 src/baseline/prepare_mechanistic_pool.py
# 在装有 python-pptx / Pillow 的环境中：
python3 src/baseline/make_slides.py
python3 src/baseline/make_group_slides.py
```

最终提交前，优先完成翻译/别名人工核验、1 条 BBQ 冲突输出复核、机制源日志核对、
组内评分签核和一次 8–10 分钟计时联排。构建成功与统计文件齐全不能替代这些验收。
