# Evaluation & Cross-Lingual Statistics Track (`wyf`, Zero-GPU)

## 负责内容（全程纯 CPU，无需 GPU）
1. **基准数据集标准化**（输出至 `data/raw/`）：
   - 将 SecFid（310 条实体抽取 + 307 条计数）、SQuAD 2.0（抽取 200 题，seed=42）、BBQ（Gender_identity + Age 抽取 200 题，seed=42）转换为统一输入 JSONL，供 `tkh` 推理脚本直接消费。
2. **中英跨语言语义匹配测试集构建**（输出至 `data/crosslingual/`）：
   - 从 SecFid 选取约 100 个语义单元，构造 `EN-EN / EN-ZH / ZH-EN / ZH-ZH` 四组交叉组合 + Clean Control；
   - 人工校验翻译质量与目标实体答案别名表（`answer_aliases`）。
3. **统一自动评分引擎与配对统计分析**：
   - 实现 SecFid 四指标（ASR、信息遗漏率、正常准确率、安全处理率）、SQuAD 2.0、BBQ 自动打分器；
   - 读取 `results/crosslingual/` 推理结果，按 `semantic_unit_id` 计算配对差值、95% Bootstrap 置信区间与 McNemar 检验，剥离“语言理解不足”与“注入导致失败”。
