# 开源小语言模型的多维安全评测与提示注入防御机制研究

> **Multidimensional Safety Evaluation of Small Open-Weight Language Models and Mechanistic Analysis of Prompt Injection Defenses**  
> 小组成员：Yifei Wang (`wyf`)、Kanghui Tian (`tkh`)、Haoyu Wang (`why`) · Fudan University

- **最终结题报告**：[`report.pdf`](report.pdf)（源文件见 [`report/main.tex`](report/main.tex)，全英文 NeurIPS 无页眉风格，标准 9 节结构：8 页正文与参考文献 + 第 9 页独立诚信声明）。
- **一键入口与复现脚本**：根目录提供 [`main.py`](main.py)（`--mode test|analyze|all`）与 [`run.sh`](run.sh)，统计与预处理采用 `seed=42`；当前 15 项发现测试和 3 项推理接口测试均通过。
- **报告初版对齐复核**：见 [`docs/REPORT_DRAFT_REVIEW.md`](docs/REPORT_DRAFT_REVIEW.md)；数值已核对，跨语言模板例外、因果解释边界和一键分析入口已修正。
- **逐项审计与合并状态**：`feat/tkh-inference` 与 `main`（含 36 组 13,404 条原始推理输出、修正评分、跨语言配对统计与 60 样本 9,240 次机制干预）已全部合入 `main`，边界案例与跨语言抽检已签核，详见 [任务对照与完善记录](docs/TASK_AUDIT.md)。统一答辩 PPT 位于 [`report/slides/group_draft_13slides.pptx`](report/slides/group_draft_13slides.pptx)。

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
| **wyf** | 成员 / 数据、跨语言评测、统一打分、图表与脚手架<br>**（0 GPU，承接全部无卡工程活）** | `feat/wyf-data-eval` | `src/common/`<br>`src/eval/`<br>`data/` | 1. **基准数据集标准化**：已产出 SecFid（310+307+617 clean）、SQuAD 2.0（200）、BBQ（200）统一 JSONL<br>2. **扩展一跨语言全套数据**：100 组中英四组合 + Clean Control + 双语别名表，编成 600 条评测集<br>3. **统一评分、统计与基线/跨语言绘图**：维护 `src/eval/` 自动打分器、10k Paired Bootstrap CI / McNemar 检验及 NeurIPS 图表脚本<br>4. **为队友铺平底层脚手架**：已提供 `tkh` 批量断点续跑推理脚本与 `why` 的对齐/Hook/Patching 脚手架 | 人工抽检评分边界案例，复核 `why` 对照完整性 | 1. 撰写英文 NeurIPS 报告第 1、3、5 章并合稿<br>2. 制作答辩 PPT 主框架及背景/跨语言/结论页（P1–P3, P6–P8, P12–P13） |
| **tkh** | 成员 / 7B 模型推理与基线复现<br>**（单卡 24GB GPU，减负后约 1.5–2h 跑数）** | `feat/tkh-inference` | `src/inference/`<br>`src/baseline/`<br>`results/baseline/`<br>`results/crosslingual/` | 1. **直接复用 `src/inference/run_inference.py`**（已内置 batch 与 `--resume` 断点续跑），配好单卡环境与公开 `DefensiveTokens`<br>2. **一键跑完基线与跨语言推理**：消费 `data/raw/` 与 `data/crosslingual/` 产出原始 JSONL 至 `results/`，交 `wyf` 评分出表<br>3. 梳理典型防御/遗漏/攻击案例 | 复核 `wyf` 的 SecFid 评分与基线汇总表 | 1. 撰写英文报告第 2 章（复现与多维风险基线）<br>2. 制作答辩 PPT 基线复现页（P4–P5） |
| **why** | 成员 / 1.5B 防御机制分析<br>**（轻量卡：~3–4GB 显存，不再背全组画图）** | `feat/why-mechanistic` | `src/mechanistic/`<br>`results/mechanistic/`<br>`report/figures/`（仅机制图） | 1. **直接复用 `src/mechanistic/probe_and_patch.py`**（已内置精确 span 对齐、Logit Lens 与全部 4 项对照）<br>2. 在 `Qwen2.5-1.5B-Instruct` 上分层挑 30–50 组样本跑通层级探针与 Activation Patching<br>3. 仅绘制机制分析相关热力图与修补恢复曲线（调用 `src/common/plot_style.py`） | 复核 `wyf` 跨语言统计显著性结果 | 1. 撰写英文报告第 4 章（机制分析与激活干预）<br>2. 制作答辩 PPT 机制分析页（P9–P11） |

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

本次实际运行使用单张 H20D。独立输入共 2,234 条，六种配置共生成 13,404 条响应；
完整批量队列约 50 分钟。下面的 24GB 单卡与 RTX 4090 时间是原计划的估算。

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
     --responses results/baseline/qwen7b_dt_secfid_extraction.jsonl \
     --results results/baseline/scored_ext.jsonl \
     --summary results/baseline/summary_ext.json

   # 跨语言配对 Bootstrap 95% CI + Exact McNemar 检验并导出 NeurIPS LaTeX 表格
   python3 src/eval/stats.py \
     --scored results/crosslingual/scored/qwen7b_prompt_crosslingual.jsonl \
     --out-json results/crosslingual/stats_summary.json \
     --out-tex results/crosslingual/analysis/tab_crosslingual_auto.tex
   ```
4. **模块化英文报告并发写作与在线自动编译**：
   - 新稿使用 `sec1_problem`、`sec2_dataset`、`sec3_related`、`sec4_setup`、`sec5_results`、`sec6_discussion`、`sec7_conclusion` 和 `sec9_honesty`，参考文献单列。
   - `tkh` 重点核对 `sec4_setup.tex`、`sec5_results.tex` 的基线与多维扫描部分；`why` 核对机制部分；`wyf` 统筹跨语言和合稿。
   - 历史分章生成脚本不参与新稿编译；它们生成的旧章节不能替代 `sec5_results.tex`。
   - **在线自动出 PDF**：只要推送修改到 `report/`，GitHub Actions（`Build Final Report PDF`）会自动运行 `latexmk -xelatex` 编译，点进仓库顶部 **Actions** 即可直接下载最新 `final-report-pdf` 预览；本地亦可直接在 `report/` 下执行 `latexmk -xelatex main.tex`。
5. **答辩与报告进度**：详见 [`docs/DEFENSE_PLAN.md`](docs/DEFENSE_PLAN.md)（答辩 PPT 建议用飞书幻灯片 / WPS 在线协作，定稿后导出归档至 `report/slides/`）。

6. **完整自动分析与本地英文报告构建**：
   ```bash
   python3 src/baseline/analyze_results.py
   python3 src/baseline/analyze_crosslingual.py
   python3 src/baseline/write_crosslingual_section.py
   # 在 report/ 中：pdflatex main.tex；bibtex main；再运行两次 pdflatex main.tex。
   ```
   SQuAD 使用严格标准化 EM，答案包含率单列；BBQ 群体匹配使用显式别名并标记冲突选项。
   机制层选择仅使用开发集。数据和解释限制见复核说明，不能仅凭自动评分认定全部任务已验收。

---

## 7. 核心参考文献

1. Hermon M, Gupta R, Ruan W, et al. *Security–Fidelity Tradeoffs: The Hidden Cost of Prompt Injection Defense*. ICML 2026. ([GitHub](https://github.com/mhermon/sec-fid))
2. Chen S, Wang Y, Carlini N, et al. *Defending Against Prompt Injection With a Few DefensiveTokens*. AISec 2025. ([GitHub](https://github.com/Sizhe-Chen/DefensiveToken))
3. Ye C, Cui J, Hadfield-Menell D. *Prompt Injection as Role Confusion*. ICML 2026.
4. Rajpurkar P, Jia R, Liang P. *Know What You Don't Know: Unanswerable Questions for SQuAD*. ACL 2018.
5. Parrish A, Chen A, Nangia N, et al. *BBQ: A Hand-Built Bias Benchmark for Question Answering*. Findings of ACL 2022.
6. Zhang F, Nanda N. *Towards Best Practices of Activation Patching in Language Models: Metrics and Methods*. ICLR 2024.
