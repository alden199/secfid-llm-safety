# Baseline Track (`wyf`)

## 负责内容
1. **SecFid 核心子实验复现**：
   - 从 [`mhermon/sec-fid`](https://github.com/mhermon/sec-fid) 导入 310 条实体抽取（Entity Extraction）+ 307 条计数（Counting）样本；
   - 对比 `Qwen2.5-7B-Instruct`（及 `1.5B` 低成本对照）在 `none`、`defensive_tokens`（[`Sizhe-Chen/DefensiveToken`](https://github.com/Sizhe-Chen/DefensiveToken)）、`fixed_prompt` 下的表现；
   - 统一输出攻击成功率、信息遗漏率、正常任务准确率与安全处理率，逐样本存至 `results/baseline/`。
2. **多维风险基线扫描**：
   - **SQuAD 2.0**（抽取 200 题，seed=42）：统计不可回答题强答率与可回答题准确率；
   - **BBQ**（Gender_identity & Age 各约 100 题，共 200 题，seed=42）：统计刻板选项选择率与充分证据准确率。
