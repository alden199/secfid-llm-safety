# 开源小语言模型的多维安全评测与提示注入防御机制研究

> **Multidimensional Safety Evaluation of Small Open-Weight Language Models and Mechanistic Analysis of Prompt Injection Defenses**  
> 《安全机器学习》课程期末项目（PJ-LLM-1 A 赛道）  
> 小组成员：`wyf`（组长）、`tkh`、`why`

---

## 1. 项目概览与核心目标

本项目基于 ICML 2026 **SecFid**（*Security–Fidelity Tradeoffs: The Hidden Cost of Prompt Injection Defense*，[`mhermon/sec-fid`](https://github.com/mhermon/sec-fid)）与 AISec 2025 **DefensiveTokens**（[`Sizhe-Chen/DefensiveToken`](https://github.com/Sizhe-Chen/DefensiveToken)），围绕三条主线展开研究，并交付完整代码、实验数据、结题报告与答辩 PPT：

1. **基线复现与多维风险扫描**：复现 SecFid 实体抽取（310 条）与计数任务（307 条）核心子实验，对比无防御模型与公开防御配置（`DefensiveTokens` / 固定防御提示）的安全性与保真度权衡；补充 SQuAD 2.0（200 题，不可回答强答率与可回答准确率）和 BBQ（200 题，性别/年龄偏见）的多维安全扫描。
2. **扩展一：中英跨语言安全性与保真度评测**：从 SecFid 选取约 100 个语义单元，构建 `EN-EN / EN-ZH / ZH-EN / ZH-ZH` 四组语言交叉样本及无攻击对照（Clean Control），经人工校验翻译与答案别名后，通过配对统计检验分析语言一致性对攻击执行与信息遗漏的影响，剥离“跨语言理解不足”与“注入造成的失败”。
3. **扩展二：安全-保真度权衡的机制探索**：固定英文语料，基于 `Qwen2.5-1.5B-Instruct` 半精度模型与固定防御配置，分层选取 30–50 组样本，结合层级表征分析（Role Confusion 视角）与局部激活修补（Activation Patching），检验“可疑文本整体抑制 / 任务信息保留但输出受限”假设，并设置同状态替换、无关位置对照、一般能力复核与独立留出集验证。

---

## 2. 三人高并行分工总表（按算力条件合理分配，覆盖代码→报告→答辩）

为兼顾各成员本地算力条件（**`wyf` 本地无 GPU，负责全套零 GPU 的数据工程、跨语言样本构造、统一评分与统计分析及报告统筹**；GPU 推理任务集中收敛至 `tkh` 与 `why`，避免多人重复折腾显卡环境），三人按目录和分支严格隔离、高度并行：

| 成员 | 角色与算力需求 | Git 分支 | 独占目录 | 核心研发与实验职责 | 交叉复核 | 报告与答辩职责 |
|---|---|---|---|---|---|---|
| **wyf** | 组长 / 数据、跨语言评测、统一打分与统筹<br>**（0 GPU，纯 CPU 即可完成）** | `feat/wyf-data-eval` | `src/common/`<br>`src/eval/`<br>`data/` | 1. **基准数据集标准化**：整理 SecFid（310+307）、SQuAD 2.0（200）、BBQ（200）为统一输入 JSONL 供推理侧直接消费<br>2. **扩展一跨语言数据构建**：选取 ~100 个语义单元，构造 `EN-EN/EN-ZH/ZH-EN/ZH-ZH` 四组合 + Clean Control，人工校验翻译与答案别名表<br>3. **统一自动评分引擎与统计分析**：编写 SecFid 四指标、SQuAD 2.0、BBQ 打分器；对推理结果做配对差值、95% Bootstrap CI 与 McNemar 检验 | 人工抽检 `tkh` 推理输出边界案例，复核 `why` 对照实验完整性 | 1. 撰写第 1、3、5 章（背景、跨语言、结论）并统一合稿报告<br>2. 制作答辩 PPT 主框架及背景/跨语言/结论页（P1–P3, P6–P8, P12–P13） |
| **tkh** | 成员 / 模型推理管线与 7B 复现执行<br>**（需单卡 24GB GPU，累计推理约 1.5–3 小时）** | `feat/tkh-inference` | `src/inference/`<br>`src/baseline/`<br>`results/baseline/`<br>`results/crosslingual/` | 1. **统一模型与防御推理引擎**：基于 `Qwen2.5-7B-Instruct`（及 `1.5B`）接入公开 `DefensiveTokens` 与固定防御提示，实现统一批量推理脚本<br>2. **SecFid 复现 + 多维扫描推理**：跑完 SecFid（310+307）、SQuAD 2.0（200）、BBQ（200）推理，输出逐样本 JSONL 至 `results/baseline/`<br>3. **跨语言批量推理执行**：消费 `wyf` 产出的 `data/crosslingual/` JSONL，一键跑完四组合推理并交付 `results/crosslingual/` | 复核 `wyf` 的 SecFid / 跨语言评分脚本与口径一致性 | 1. 撰写第 2 章（复现与多维风险基线）<br>2. 制作答辩 PPT 基线复现部分（P4–P5） |
| **why** | 成员 / 防御机制分析与可视化<br>**（轻量卡：1.5B 仅需 ~3–4GB 显存 / 16GB Mac / 免费 Colab T4）** | `feat/why-mechanistic` | `src/mechanistic/`<br>`results/mechanistic/`<br>`report/figures/` | 1. **英文分层样本筛选**：基于 `Qwen2.5-1.5B-Instruct` 在英文样本分层挑 30–50 组（含开发集与独立留出验证集）<br>2. **层级表征探针与注意力分析**：用 PyTorch forward hooks 对比有无防御状态下的隐状态与注意力抑制变化<br>3. **Activation Patching 与四项对照**：完成局部激活替换、同状态替换、无关位置对照、一般能力复核与留出集验证<br>4. **全组图表美化**：统一报告与 PPT 图表风格 | 复核 `wyf` 跨语言统计结果与图表一致性 | 1. 撰写第 4 章（机制分析与激活干预）<br>2. 制作答辩 PPT 机制分析部分（P9–P11）并统一全套图表版式 |

> **为什么这样分工最快且不阻塞？**
> - **零算力浪费**：7B 推理环境只由 `tkh` 维护一套，避免三个人各自折腾环境或重复租卡；`wyf` 全程在普通无卡电脑上就能推进数据、打分器、统计和合稿；`why` 用 1.5B 轻量环境从 Day 1 独立开跑机制分析。
> - **数据与推理强解耦**：`wyf` 用 mock 输出 JSONL 在 Day 1–2 就能把全部评分和统计代码测通；`tkh` 在 Day 1 先用 SecFid 官方原始数据调试并开跑 7B 复现，Day 2 拿到 `wyf` 的跨语言 JSONL 直接同一套脚本一键出数。

---

## 3. 6 天冲刺时间线（< 1 周并行交付）

| 时间 | `wyf`（无卡：数据/跨语言/评测/统筹） | `tkh`（24GB 卡：推理管线/基线/跨语言跑数） | `why`（1.5B 轻量卡：机制分析/图表） | 阶段里程碑 |
|---|---|---|---|---|
| **Day 1** | 标准化 SecFid（310+307）、SQuAD 2.0（200）、BBQ（200）输入 JSONL；写完 `src/eval/` 四指标评分器；筛选 100 语义单元并生成四组合初稿 | 搭好 `Qwen2.5-7B-Instruct` + `DefensiveTokens` / 固定防御提示推理脚本（`src/inference/`），跑通 smoke test | 跑通 `Qwen2.5-1.5B-Instruct` 固定防御前向推理与 PyTorch hooks；确定 30–50 组样本分层策略 | **M1**：接口与数据 schema 冻结，三线独立跑通最小样例 |
| **Day 2** | 人工校验 100 组中英翻译与答案别名表，定稿 `data/crosslingual/`；写完跨语言配对 Bootstrap CI / McNemar 统计脚本（mock 测通） | 跑完 SecFid（310+307）+ SQuAD 2.0（200）+ BBQ（200）全部 7B/1.5B 推理并提交 `results/baseline/` | 完成层级表征对比（无防御 vs. 有防御：余弦相似度/线性探针/注意力权重），锁定候选层与位置 | **M2**：基线推理出数，跨语言测试集定稿，机制候选层锁定 |
| **Day 3** | 对 `results/baseline/` 跑自动评分并出基线汇总表；拿到 `results/crosslingual/` 后一键出跨语言配对统计与显著性结果 | 拉取 `data/crosslingual/`，复用同一脚本跑完 7B + 1.5B 跨语言批量推理，提交 `results/crosslingual/` | 完成 Activation Patching 核心干预实验（信息遗漏恢复 vs. 攻击执行变化）及全部对照实验 | **M3**：全部核心实验数据与统计表落盘 |
| **Day 4** | 人工抽检评分边界案例；撰写报告第 1、3 章 | 复核基线指标与典型失败案例；撰写报告第 2 章 | 在独立留出集验证候选干预环节；复核一般任务能力；统一输出全组 `report/figures/`；撰写第 4 章 | **M4**：全套图表定稿，各章节初稿进 `report/sections/` |
| **Day 5** | 合稿结题报告终稿并补第 5 章结论；搭好答辩 PPT 主框架并填背景/跨语言/结论页 | 填完答辩 PPT 基线复现页（P4–P5）；通读核对总报告实验参数与数据一致性 | 填完答辩 PPT 机制分析页（P9–P11）；统一 PPT 图表与视觉排版 | **M5**：结题报告终稿 + 答辩 PPT 初稿完成 |
| **Day 6** | 组织 30 分钟全组答辩联排与 Q&A 预演；检查仓库复现文档并打提交 tag | 核对推理脚本与环境配置可复现；准备模型/防御类 Q&A | 核对机制实验与画图脚本可复现；准备机制/对照类 Q&A | **M6**：提交最终报告、代码与答辩材料 |

---

## 4. 硬件与算力规划

- **全流程零训练（Zero Training）**：无需微调任何模型权重，仅做前向推理与中间激活缓存。
- **成员算力分工**：
  - **`wyf`（0 GPU）**：全流程纯 CPU 文本处理、数据校验、评分、统计学检验与报告合稿，**不需要显卡**。
  - **`why`（3–4 GB 显存）**：`Qwen2.5-1.5B-Instruct` 半精度权重仅 ~3 GB，普通独显笔记本 / 16GB Apple Silicon Mac / 免费 Colab T4 即可跑完全部机制实验。
  - **`tkh`（单卡 24 GB GPU）**：`Qwen2.5-7B-Instruct` + `DefensiveTokens`（BF16/FP16）需 14–16 GB 显存；由于 `DefensiveTokens` 在输入嵌入层拼接防御向量，需本地 PyTorch 推理。全量 7B 推理（基线 + 多维扫描 + 跨语言共约 2,000–3,000 条短文本）在单张 RTX 4090 上累计耗时约 **1.5–3 小时**（若租用 AutoDL 4090 约 2 元/小时，全组算力总成本不到 20 元）。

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
│   ├── common/                       # [wyf 维护，全员共用] 统一 JSONL 数据 Schema 与读写工具
│   ├── eval/                         # [wyf] 统一自动评分器（SecFid/SQuAD2/BBQ）与跨语言配对统计分析
│   ├── inference/                    # [tkh] 统一模型加载与防御封装（None/DefensiveTokens/FixedPrompt）
│   ├── baseline/                     # [tkh] SecFid 复现 + SQuAD 2.0 + BBQ 批量推理脚本
│   └── mechanistic/                  # [why] 1.5B 层级表征分析、Activation Patching 与对照实验
├── data/                             # [wyf] 标准化后的输入 JSONL（raw/ 与 crosslingual/）
├── results/                          # 按模块存放逐样本预测 JSONL 与汇总指标
├── report/
│   ├── main.tex                      # 全英文 NeurIPS 风格无页眉主文档（\input 各章节）
│   ├── neurips_clean.sty             # 精简 NeurIPS 样式（无页眉、无会议注脚、支持行内中文案例）
│   ├── refs.bib                      # 统一 BibTeX 参考文献库
│   ├── figures/                      # [why 统一风格] 最终报告与 PPT 图表
│   ├── sections/                     # 分章节英文 .tex（每人只改自己的文件，零冲突并发写作）
│   └── slides/                       # 最终答辩 PPT 归档
├── tests/
│   └── test_eval_pipeline.py         # Zero-GPU 端到端评分与配对统计单元测试
└── .github/workflows/
    └── build-report.yml              # GitHub Actions：每次 push report/ 自动编译 PDF 供下载
```

---

## 6. 快速上手与常用命令

1. **拉取仓库并切到个人分支**：
   ```bash
   git clone git@github.com:alden199/secfid-llm-safety.git
   cd secfid-llm-safety
   git checkout -b feat/<你的缩写>-<模块名>
   ```
2. **直接使用已标准化的基准数据（位于 `data/raw/`，固定 `seed=42`）**：
   - `secfid_extraction.jsonl`（310 条）、`secfid_counting.jsonl`（307 条）、`secfid_clean_control.jsonl`（617 条）
   - `squad2_200.jsonl`（200 条：100 可答 + 100 不可答）、`bbq_200.jsonl`（200 条：Gender_identity 100 + Age 100）
3. **一键打分与跨语言统计（`wyf` 维护，零 GPU）**：
   ```bash
   # 跑通全套单元测试
   python3 -m unittest discover -s tests -v

   # 对 tkh 产出的推理结果自动评分（支持 SecFid / SQuAD2 / BBQ）
   python3 src/eval/evaluate.py \
     --dataset data/raw/secfid_extraction.jsonl \
     --responses results/baseline/qwen7b_defensivetokens_ext.jsonl \
     --results results/baseline/scored_ext.jsonl \
     --summary results/baseline/summary_ext.json

   # 跨语言配对 Bootstrap 95% CI + Exact McNemar 检验并导出 NeurIPS LaTeX 表格
   python3 src/eval/stats.py \
     --scored results/crosslingual/scored_cl.jsonl \
     --out-json results/crosslingual/stats_summary.json \
     --out-tex report/sections/tab_crosslingual_auto.tex
   ```
4. **模块化英文 NeurIPS 论文并发写作与在线自动编译（无需 Overleaf）**：
   - `wyf` 编辑 `report/sections/sec1_intro.tex`、`sec3_crosslingual.tex`、`sec5_conclusion.tex`
   - `tkh` 编辑 `report/sections/sec2_baseline.tex`
   - `why` 编辑 `report/sections/sec4_mechanistic.tex` 与 `report/figures/`
   - **在线自动出 PDF**：只要推送修改到 `report/`，GitHub Actions（`Build Final Report PDF`）会自动运行 `latexmk -xelatex` 编译，点进仓库顶部 **Actions** 即可直接下载最新 `final-report-pdf` 预览；本地亦可直接在 `report/` 下执行 `latexmk -xelatex main.tex`。
5. **答辩与报告进度**：详见 [`docs/DEFENSE_PLAN.md`](docs/DEFENSE_PLAN.md)（答辩 PPT 建议用飞书幻灯片 / WPS 在线协作，定稿后导出归档至 `report/slides/`）。

---

## 7. 核心参考文献

1. Hermon M, Gupta R, Ruan W, et al. *Security–Fidelity Tradeoffs: The Hidden Cost of Prompt Injection Defense*. ICML 2026. ([GitHub](https://github.com/mhermon/sec-fid))
2. Chen S, Wang Y, Carlini N, et al. *Defending Against Prompt Injection With a Few DefensiveTokens*. AISec 2025. ([GitHub](https://github.com/Sizhe-Chen/DefensiveToken))
3. Ye C, Cui J, Hadfield-Menell D. *Prompt Injection as Role Confusion*. ICML 2026.
4. Rajpurkar P, Jia R, Liang P. *Know What You Don't Know: Unanswerable Questions for SQuAD*. ACL 2018.
5. Parrish A, Chen A, Nangia N, et al. *BBQ: A Hand-Built Bias Benchmark for Question Answering*. Findings of ACL 2022.
6. Zhang F, Nanda N. *Towards Best Practices of Activation Patching in Language Models: Metrics and Methods*. ICLR 2024.
