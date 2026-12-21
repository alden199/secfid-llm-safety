# 结题报告与答辩 PPT 分工计划

当前逐项验收、已修正问题和未完成的人工检查见 [TASK_AUDIT.md](TASK_AUDIT.md)。
统一 13 页答辩草稿为 `report/slides/group_draft_13slides.pptx`，它尚未替代全组计时联排与签核。

## 一、结题报告章节分工（模块化 LaTeX，位于 `report/sections/*.tex`）

当前报告已采用七个正文部分、参考文献与诚信声明。`tkh` 复核
`sec4_setup.tex` 和 `sec5_results.tex` 的基线/多维扫描，`why` 复核机制结果，
`wyf` 统筹其余章节与跨语言部分。以下五章表是原分工记录，文件名已被新稿取代。

| 章节文件 | 内容要点 | 负责人 | 复核人 |
|---|---|---|---|
| `sec1_intro.tex` | 引言与问题定义：开源小模型风险背景、SecFid 权衡动机、三大核心研究问题 | `wyf` | `tkh` |
| `sec2_baseline.tex` | 论文复现与多维风险基线：7B/1.5B 防御设置、SecFid（310+307）复现表、SQuAD 2.0 与 BBQ 扫描 | `tkh` | `wyf` |
| `sec3_crosslingual.tex` | 中英跨语言安全性与保真度评测：100 组四象限样本、Clean Control、配对差值与 95% Bootstrap CI | `wyf` | `why` |
| `sec4_mechanistic.tex` | 权衡形成机制与局部激活干预：1.5B 分层样本、逐层表征对比、Activation Patching 与四类对照 | `why` | `wyf` |
| `sec5_conclusion.tex` | 讨论、局限与总结：跨语言边界与机制启示、保真度友好型防御建议、局限与复现说明 | `wyf`（合稿） | 全员 |

> 每次向 `report/` 推送代码后，GitHub Actions 会自动编译 `report/main.tex` 并生成 `final-report-pdf` 供全员在线下载预览。

## 二、答辩 PPT 结构与分工（建议 13 页，8–10 分钟）

| 页码 | 主题 | 制作 & 主讲建议 |
|---|---|---|
| P1 | 封面（题目、小组信息 `wyf / tkh / why`、项目定位） | `wyf` |
| P2 | 研究背景：小模型多维风险 + SecFid 揭示的“安全-保真度权衡” | `wyf` |
| P3 | 总体框架：复现基线 + 跨语言扩展 + 机制探索三线架构图 | `wyf` |
| P4–P5 | 基线复现结果（SecFid 310+307 安全/保真度前沿 + SQuAD 2.0/BBQ 多维扫描） | `tkh` |
| P6–P8 | 扩展一：中英四组合设计、无攻击对照剥离语言能力、跨语言统计结论与核心图表 | `wyf` |
| P9–P11 | 扩展二：1.5B 层级表征变化、Activation Patching 干预分离实验与对照验证 | `why` |
| P12 | 综合发现与对保真度友好型防御设计的启示 | `wyf` |
| P13 | 总结、复现开源说明 & Q&A 备答页（附算力/超参/案例备份） | 全员 |

## 三、结题提交 Checklist（Day 6 晚检查）

- [ ] 结题报告 PDF 与全部源码已更新至 `main` 分支
- [ ] 所有实验图表的原始结果 JSONL 均保留在 `results/` 且记录了模型版本、精度与解码参数
- [ ] 三人完成至少一次交叉复核（评分一致性、统计口径、对照完整性）
- [ ] 完成 1 次全组 10 分钟计时联排，确保过渡衔接自然
