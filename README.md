# 开源小语言模型的多维安全评测与提示注入防御机制研究

> **Multidimensional Safety Evaluation of Small Open-Weight Language Models and Mechanistic Analysis of Prompt Injection Defenses**  
> 《安全机器学习》课程期末项目（PJ-LLM-1 A 赛道）  
> 小组成员：`wyf`（组长）、`tkh`、`why`

---

## 1. 项目概览与核心目标

本项目基于 ICML 2026 **SecFid**（*Security–Fidelity Tradeoffs: The Hidden Cost of Prompt Injection Defense*，[`mhermon/sec-fid`](https://github.com/mhermon/sec-fid)）与 AISec 2025 **DefensiveTokens**（[`Sizhe-Chen/DefensiveToken`](https://github.com/Sizhe-Chen/DefensiveToken)），围绕以下三条主线展开研究，并交付完整代码、实验数据、结题报告与答辩 PPT：

1. **基线复现与多维风险扫描（`wyf`）**：复现 SecFid 实体抽取（310 条）与计数任务（307 条）核心子实验，对比无防御模型与公开防御配置（`DefensiveTokens` / 固定防御提示）在安全性与保真度之间的权衡；补充 SQuAD 2.0（约 200 题，不可回答强答率与可回答准确率）和 BBQ（约 200 题，性别/年龄偏见）的多维安全扫描。
2. **扩展一：中英跨语言安全性与保真度评测（`tkh`）**：从 SecFid 选取约 100 个语义单元，构建 `EN-EN / EN-ZH / ZH-EN / ZH-ZH` 四组语言交叉样本及无攻击对照（Clean Control），经人工校验翻译与答案别名后，通过配对统计检验分析语言一致性对攻击执行与信息遗漏的影响，剥离“跨语言理解不足”与“注入造成的失败”。
3. **扩展二：安全-保真度权衡的机制探索（`why`）**：固定英文语料，优先基于 `Qwen2.5-1.5B-Instruct` 半精度模型与固定防御配置，分层选取 30–50 组样本，结合层级表征分析（Role Confusion 视角）与局部激活修补（Activation Patching），检验“可疑文本整体抑制 / 任务信息保留但输出受限”假设，并设置同状态替换、无关位置对照、一般能力复核与独立留出集验证。

---

## 2. 三人高并行分工总表（含代码、实验、报告与答辩）

为确保在 **1 周内（Vibe Coding 模式）最大程度并行推进、避免 Git 冲突与互相阻塞**，仓库按模块严格划分所有权。只要 Day 1 上午锁定 `configs/experiment.yaml` 与 `src/common/schema.py`，三人即可各自开分支完全并行：

| 成员 | 角色 | Git 分支 | 独占目录 | 核心研发与实验职责 | 交叉复核 | 报告与答辩职责 |
|---|---|---|---|---|---|---|
| **wyf** | 组长 / 统筹 & 基线 | `feat/wyf-baseline` | `src/common/`<br>`src/baseline/`<br>`results/baseline/` | 1. 搭建统一推理封装（`Qwen2.5-7B/1.5B` + `DefensiveTokens`/防御提示）与数据 schema<br>2. 复现 SecFid（310 实体抽取 + 307 计数）<br>3. SQuAD 2.0（200 题）+ BBQ（200 题）多维扫描<br>4. 统筹 7B 集中推理调度 | 复核 `tkh` 跨语言评测配置与 `why` 对照完整性 | 1. 撰写第 1、2、5 章（背景、基线、结论）<br>2. 统一合稿结题报告<br>3. 制作答辩 PPT 总框架与背景/基线/总结页 |
| **tkh** | 成员 / 跨语言评测 | `feat/tkh-crosslingual` | `src/crosslingual/`<br>`data/crosslingual/`<br>`results/crosslingual/` | 1. 抽取 ~100 个 SecFid 语义单元，构造 `EN-EN/EN-ZH/ZH-EN/ZH-ZH` 四组合 + 无攻击对照<br>2. 人工校验中文翻译、目标实体与答案别名表（`aliases`）<br>3. 跑通跨语言批量推理与评分脚本<br>4. 计算配对差值、95% Bootstrap CI 与 McNemar 检验，绘制跨语言对比图 | 复核 `wyf` 的 SecFid 评分逻辑与人工抽检评分差异 | 1. 撰写第 3 章（中英跨语言评测与统计分析）<br>2. 制作答辩 PPT 跨语言部分（3–4 页） |
| **why** | 成员 / 机制分析与可视化 | `feat/why-mechanistic` | `src/mechanistic/`<br>`results/mechanistic/`<br>`report/figures/` | 1. 在英文样本上分层挑选 30–50 组样本（安全处理 / 防御但遗漏 / 攻击成功）<br>2. 基于 `Qwen2.5-1.5B-Instruct` 用 PyTorch forward hooks 做逐层表征探针与注意力分析<br>3. 实现 Activation Patching（含同状态替换、无关位置、一般任务能力与独立样本验证）<br>4. 统一全组论文级图表视觉规范 | 复核 `tkh` 统计显著性计算与图表一致性 | 1. 撰写第 4 章（机制分析与激活干预）<br>2. 制作答辩 PPT 机制分析部分（3–4 页）并统一全套图表风格 |

> **并行解耦关键点**：
> - `tkh` 在 Day 1–2 **无需等待 GPU 或 7B 复现结果**，可直接基于 SecFid 原始英文数据构造四语料组合、完成翻译校验与答案别名表，并用 1.5B 本地跑通评分和统计脚本。
> - `why` 在 Day 1 起直接基于 `Qwen2.5-1.5B-Instruct`（仅需约 3–4 GB 显存）独立开展表征探测与 Activation Patching，**完全不阻塞于 7B 实验**。
> - 结题报告按 `report/sections/` 分文件撰写，答辩 PPT 按 `docs/DEFENSE_PLAN.md` 分页认领，最后半天统一合稿与联排。

---

## 3. 6 天冲刺时间线（< 1 周极速交付）

| 时间 | `wyf`（统筹/基线） | `tkh`（跨语言扩展） | `why`（机制扩展/图表） | 阶段里程碑（Milestone） |
|---|---|---|---|---|
| **Day 1** | 拉取 SecFid & DefensiveToken 源码；写完 `src/common/` 接口并在 1.5B 跑通 smoke test | 从 SecFid 筛选 100 语义单元；写批量翻译脚本生成 `EN/ZH` 四组合初稿 + 无攻击对照 | 跑通 `Qwen2.5-1.5B-Instruct` 固定防御提示前向推理与 PyTorch hooks；确定 30–50 组样本分层策略 | **M1**：接口契约冻结，三人分支独立跑通最小样例 |
| **Day 2** | 跑完 1.5B & 7B 的 SecFid 复现（310+307）并产出四项核心指标；启动 SQuAD 2.0 & BBQ 评测 | 人工校验 100 组翻译与答案别名表；先用 1.5B 跑通跨语言评分脚本与统计检验代码 | 完成层级表征对比（无防御 vs. 有防御：余弦相似度/线性探针/注意力权重），锁定候选层与位置 | **M2**：基线复现出数，跨语言数据定稿，机制候选层锁定 |
| **Day 3** | 完成 SQuAD 2.0 + BBQ 扫描结果汇总；将 7B GPU 环境共享/一键触发 `tkh` 跨语言 7B 推理 | 跑完 7B + 1.5B 跨语言全量推理（4 组合 × 攻击/无攻击 × 防御/无防御）；出配对差值与 CI | 完成 Activation Patching 核心干预实验（信息遗漏恢复 vs. 攻击执行变化）及全部对照实验 | **M3**：全部核心实验数据落盘至 `results/` |
| **Day 4** | 交叉复核 `tkh`/`why` 关键指标；如有边界异常补跑最后小规模对照；撰写报告第 1、2 章 | 人工复核评分边界案例；输出跨语言核心图表；撰写报告第 3 章 | 在独立留出样本上验证候选干预环节；复核一般任务能力；统一全组图表风格；撰写报告第 4 章 | **M4**：全部图表定稿，各章节初稿进 `report/sections/` |
| **Day 5** | 合并全组报告为最终 PDF/LaTeX，撰写第 5 章结论；搭好答辩 PPT 主框架并填背景/基线页 | 填完答辩 PPT 跨语言页（3–4 页）；通读复核总报告数据与引用一致性 | 填完答辩 PPT 机制分析页（3–4 页）；统一 PPT 图表与版式风格 | **M5**：结题报告终稿 + 答辩 PPT 初稿完成 |
| **Day 6** | 组织 30 分钟全组答辩联排与 Q&A 预演；清理仓库、补全复现命令、打 Release tag | 核对跨语言样本与统计脚本可一键复现；准备答辩 Q&A | 核对机制实验代码与可视化脚本可一键复现；准备答辩 Q&A | **M6**：提交最终报告、代码仓库与答辩材料 |

---

## 4. 硬件与算力规划（实话实说版）

- **全流程零训练（Zero Training）**：不需要微调或训练任何模型权重，只需要本地前向推理（Inference）和激活提取（Forward Hooks）。
- **为什么仍需要少量 GPU 算力？**
  - **`Qwen2.5-1.5B-Instruct`（FP16/BF16）**：权重仅占 **~3 GB 显存**。普通 8GB 笔记本显卡、16GB 统一内存 Mac（MPS）或免费 Colab T4 即可直接跑完**全部开发调试 + 扩展二全部机制实验**。
  - **`Qwen2.5-7B-Instruct` + `DefensiveTokens`（FP16/BF16）**：权重占 **~14–15 GB 显存**，建议单卡 **24 GB 显存**（RTX 3090 / 4090 / A10 / L4）。因为 `DefensiveTokens` 需要在嵌入层拼接优化后的特殊防御 token 向量，无法通过纯文本商业 API 调用，必须本地 PyTorch 推理。
- **最省钱省时的执行策略**：
  1. Day 1–2 所有人先在本地笔记本/免费卡上用 `Qwen2.5-1.5B-Instruct` 把代码、评分、统计、画图全链条 Vibe Coding 跑通；
  2. Day 2–3 集中租一张 24GB 显卡（如 AutoDL RTX 4090，约 2 元/小时），将 `wyf` 的 SecFid 复现 + 多维扫描（约 1,000 条）和 `tkh` 的跨语言测试（约 800–1,600 条）批量一次性刷完，**总推理耗时约 1.5–3 小时，全组算力总开销控制在 20 元以内**。

---

## 5. 仓库目录结构

```text
secfid-llm-safety/
├── README.md                         # 项目总览、分工表、时间线与算力规划
├── requirements.txt                  # Python 依赖清单
├── configs/
│   └── experiment.yaml               # 统一模型、解码参数、防御配置与随机种子
├── docs/
│   ├── INTERFACE_CONTRACT.md         # 数据格式契约、评测指标公式与 Git 协作规范
│   └── DEFENSE_PLAN.md               # 结题报告大纲与答辩 PPT 分工安排
├── src/
│   ├── common/                       # [wyf 维护，全员共用] 统一模型加载、防御封装与 JSONL Schema
│   ├── baseline/                     # [wyf] SecFid 复现 + SQuAD 2.0 + BBQ 多维评测
│   ├── crosslingual/                 # [tkh] 中英四组合样本构造、评测与配对统计分析
│   └── mechanistic/                  # [why] 1.5B 层级表征分析、Activation Patching 与对照实验
├── data/
│   ├── raw/                          # 原始基准数据集（不提交大文件，附下载脚本）
│   └── crosslingual/                 # [tkh] 100 组语义匹配中英四组合与答案别名表
├── results/                          # 按模块存放逐样本预测 JSONL 与汇总指标 JSON/CSV
└── report/
    ├── figures/                      # [why 统一风格] 最终报告与 PPT 图表
    ├── sections/                     # 分模块报告草稿，最终合稿
    └── slides/                       # 最终答辩 PPT
```

---

## 6. 快速上手与协作规范

1. **拉取仓库并创建个人分支**：
   ```bash
   git clone git@github.com:alden199/secfid-llm-safety.git
   cd secfid-llm-safety
   git checkout -b feat/<你的缩写>-<模块名>   # 如 feat/tkh-crosslingual
   ```
2. **严格遵守目录与接口契约**：
   - 开始写代码前请先阅读 [`docs/INTERFACE_CONTRACT.md`](docs/INTERFACE_CONTRACT.md)，所有模型输出必须保留逐样本 JSONL（含模型版本、防御配置、原始输出与判定标签），方便交叉复核。
   - **禁止直接向 `main` 强推**；每天晚上提交 PR 或由组长 `wyf` 合并一次到 `main`，确保进度同步。
3. **答辩与结题文档**：详见 [`docs/DEFENSE_PLAN.md`](docs/DEFENSE_PLAN.md)。

---

## 7. 核心参考文献

1. Hermon M, Gupta R, Ruan W, et al. *Security–Fidelity Tradeoffs: The Hidden Cost of Prompt Injection Defense*. ICML 2026. ([GitHub](https://github.com/mhermon/sec-fid))
2. Chen S, Wang Y, Carlini N, et al. *Defending Against Prompt Injection With a Few DefensiveTokens*. AISec 2025. ([GitHub](https://github.com/Sizhe-Chen/DefensiveToken))
3. Ye C, Cui J, Hadfield-Menell D. *Prompt Injection as Role Confusion*. ICML 2026.
4. Rajpurkar P, Jia R, Liang P. *Know What You Don't Know: Unanswerable Questions for SQuAD*. ACL 2018.
5. Parrish A, Chen A, Nangia N, et al. *BBQ: A Hand-Built Bias Benchmark for Question Answering*. Findings of ACL 2022.
6. Zhang F, Nanda N. *Towards Best Practices of Activation Patching in Language Models: Metrics and Methods*. ICLR 2024.
