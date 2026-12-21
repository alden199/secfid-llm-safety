# 队友报告初版对齐复核

复核对象：`main` 的 `11b7eef`（新增 9 部分报告，根目录 `report.pdf`）。
该版本已经纳入 tkh 的推理、修正评分和跨轨审计；报告源码重构为
`sec1_problem` 至 `sec7_conclusion`、参考文献和 `sec9_honesty`。

## 已核对一致的内容

- 18 行 SecFid pooled/per-task 与 SQuAD/BBQ 表格数值，均与保存的汇总一致。
- 12 行跨语言表格的点估计、差值与 Holm 校正 p 值，与 `all_stats.json` 一致。
- 5 行机制探针表格与 60 样本汇总一致。开发集选层后的负验证结果已保留。
- 当前 600 条理想响应全部通过；列出的 extraction aliases 中没有执行 marker 碰撞。
  这仅检查当前参考集合，不证明所有任意输出零碰撞或全文翻译质量。
- 队友记录了 20 条翻译人工抽检、80 条自动核验与 3 个评分边界签核。
  已保留这些记录；未将抽检扩大表述为全量人工标注。

## 本次已修正

1. 摘要限定“11–24 pp 下降”为三个主要 7B 配置。官方模板无 token 对照是反例：
   ZH–EN 安全处理率差值为 +6 pp。EN–ZH 在此对照的 Holm p=0.0947，
   不应声称所有 7B 配置都显著下降。
2. 不再由 clean 准确率直接推断“排除语言理解因素”；干净任务和混合语言注入
   需求不同，该比较只能描述关联。固定提示与 tokens 的 ZH–EN 差异在 Holm
   校正后不显著（0.3507、0.3686），现已明确。
3. 机制负验证不再用于“证明分布式而非单点机制”。符号反转的归因、无关位置
   控制和案例解释也改为与现有证据相称的表述。
4. 当前 aliases 的零碰撞检查可复现，但仓库没有支持“曾修正具体三类碰撞”的
   变更记录；改为报告本次检查的范围。“round-trip”明确为 CSV 重建而非模型回译。
5. `requirements.txt` 是最低版本要求，不是精确 lock；报告列出已记录的推理环境版本。
6. 修复 `main.py --mode analyze|all` 缺少机制汇总参数的错误，明确使用 60 样本文件。
   新稿数值检查也已加入分析入口。重跑核验表会保留 source 不变时的 reviewer 字段。
7. 复现说明更新到新章节布局。诚信声明中的 AI 辅助范围按实际工作流表述，保留
   已记录的人工复核范围与作者最终责任。

## 如何复查

```bash
python3 main.py --mode all
python3 src/baseline/check_report_alignment.py
python3 src/baseline/prepare_review_materials.py
```

数值检查落盘于 `results/baseline/review/report_alignment.json`。
报告仍需作者最终通读、核对引用和课程格式要求。已记录的人工抽检与签核不被撤回；
本次不替组员填写实际联排用时。
