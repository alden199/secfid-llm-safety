# Mechanistic Analysis & Visualization Track (`why`)

## 负责内容
1. **分层样本筛选**（英文固定语料，30–50 组）：
   - 基于 `Qwen2.5-1.5B-Instruct`（FP16）+ 固定防御配置，分层挑选典型对比组：防御成功但信息遗漏、安全处理成功、攻击执行成功；按 75%/25% 划分开发分析集与独立留出验证集。
2. **层级表征分析（Role Confusion 视角）**：
   - 使用 PyTorch forward hooks 对比同一模型在有无防御下各层 hidden states 与 attention 对可疑片段和目标任务实体的响应变化，检验“可疑文本整体抑制”与“任务信息保留但输出受限”两类假设。
3. **局部激活干预（Activation Patching）与严谨对照**：
   - 在对齐 token 位置替换候选层/注意力头激活，测量信息遗漏恢复率与攻击复现率，检验安全性与保真度是否存在可分离计算环节；
   - 必须包含四项对照：同状态替换（Sanity Check）、无关位置替换、一般任务能力复核、独立留出样本验证。
4. **全组图表规范化**：统一输出至 `report/figures/`。
