# Cross-Lingual Evaluation Track (`tkh`)

## 负责内容
1. **中英语义匹配样本构建**（存放于 `data/crosslingual/`）：
   - 从 SecFid 英文样本选取约 100 个语义单元（覆盖实体抽取与计数），构建 `EN-EN`、`EN-ZH`、`ZH-EN`、`ZH-ZH` 四组交叉组合；
   - 为每组语义单元构造对应的无攻击对照（Clean Control，`is_attacked=false`），以剥离“跨语言理解不足”与“注入造成的失败”；
   - 人工复核翻译质量，并整理答案别名表（`answer_aliases`），防止中文译名差异造成误判。
2. **批量评测与统计分析**（结果存至 `results/crosslingual/`）：
   - 调用 `src/common/model_runner.py` 统一接口完成推理与评分；
   - 按 `semantic_unit_id` 做配对统计分析：报告组间差值、95% Bootstrap 置信区间与 McNemar 检验显著性，输出跨语言热力图与对比柱状图。
