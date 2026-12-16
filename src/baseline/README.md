# Baseline & Cross-Lingual Inference Track (`tkh`, 24GB GPU)

## 负责内容（集中承担 7B 推理）
1. **公共模型与防御推理引擎**（`src/inference/`）：
   - 封装 `Qwen2.5-7B-Instruct`（及 `1.5B` 对照）在 `none`、`defensive_tokens`（[`Sizhe-Chen/DefensiveToken`](https://github.com/Sizhe-Chen/DefensiveToken)）、`fixed_prompt` 下的批量前向推理脚本；
   - 输入任意符合 `docs/INTERFACE_CONTRACT.md` 的 JSONL 文件，逐样本输出 `raw_output` JSONL。
2. **基线复现与多维扫描推理执行**（输出至 `results/baseline/`）：
   - 跑完 SecFid（310 实体抽取 + 307 计数）、SQuAD 2.0（200 题）与 BBQ（200 题）全部配置推理。
3. **跨语言批量推理执行**（输出至 `results/crosslingual/`）：
   - 消费 `wyf` 定稿的 `data/crosslingual/` JSONL，一键跑完 `EN-EN / EN-ZH / ZH-EN / ZH-ZH` 及无攻击对照推理，交付 `wyf` 做统计分析。
