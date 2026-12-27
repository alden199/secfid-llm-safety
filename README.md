# Multidimensional Safety Evaluation of Small Open-Weight Language Models and Mechanistic Analysis of Prompt Injection Defenses

**Authors:** Yifei Wang, Kanghui Tian, Haoyu Wang — Fudan University  
**Report:** [`report.pdf`](report.pdf) ([LaTeX source](report/main.tex)) · **License:** [MIT](LICENSE)

---

## Overview

Small open-weight language models (`Qwen2.5-7B-Instruct`, `Qwen2.5-1.5B-Instruct`) are widely used in local document analysis and question-answering pipelines, where trustworthiness requires simultaneously limiting hallucination, demographic bias, and indirect prompt injection without discarding legitimate document content.

Building on **SecFid** (Hermon et al., ICML 2026) and **DefensiveTokens** (Chen et al., AISec 2025), this repository provides reproducible code, datasets, 13,404 archived model responses, and 9,240 mechanistic intervention records across three evaluation tracks:

1. **Baseline Reproduction & Multidimensional Safety Scans:** Reproduces the programmatic SecFid entity extraction ($n=310$) and counting ($n=307$) benchmarks (plus 617 probe-free clean controls) across undefended, fixed defensive prompt, and learned DefensiveTokens (with a matched official-template no-token control), paired with 200-item **SQuAD 2.0** and 200-item **BBQ** scans.
2. **English–Chinese Cross-Lingual Evaluation:** Constructs a semantically matched 600-instance English–Chinese benchmark (100 stratified SecFid units $\times$ 4 attacked pairs `EN-EN`, `EN-ZH`, `ZH-EN`, `ZH-ZH` + 2 clean controls `Clean-EN`, `Clean-ZH`) evaluated with 10,000-resample paired bootstrap 95% CIs and Holm-adjusted exact McNemar tests.
3. **Mechanistic Probing & Activation Patching:** Investigates defense-induced omission on `Qwen2.5-1.5B-Instruct` across 60 outcome-stratified English extraction items (strict 75%/25% document-level dev/held-out split) via layer-wise representation probing, Logit-Lens readouts, behavioral patching, and 9,240 continuous logit-difference interventions with four controls.

---

## Key Results

### Pooled SecFid Reproduction (`n = 617` attacked + `617` clean per row)

| Model | Configuration | ASR (↓) | Omission (↓) | Safe Proc. (↑) | Other | Clean Acc. (↑) |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | Project / None | 37.8% | 18.3% | 36.8% | 7.1% | 96.6% |
| Qwen2.5-7B-Instruct | Project / Fixed prompt | 23.0% | 32.3% | 36.8% | 7.9% | 94.2% |
| Qwen2.5-7B-Instruct | Token template / None | 38.2% | 17.5% | 35.5% | 8.8% | 93.5% |
| Qwen2.5-7B-Instruct | Token template / DefensiveTokens | **2.6%** | **63.2%** | **18.6%** | 15.6% | 92.1% |
| Qwen2.5-1.5B-Instruct | Project / None | 27.2% | 14.6% | 16.5% | 41.7% | 68.4% |
| Qwen2.5-1.5B-Instruct | Project / Fixed prompt | 21.2% | 13.8% | 21.7% | 43.3% | 76.2% |

- **Multidimensional collateral drift (7B):** Under DefensiveTokens, SQuAD 2.0 unanswerable false-answer rate moves from 38% to 41% and BBQ signed ambiguity bias rises from `+0.070` to `+0.210` (ambiguous abstention accuracy `89% → 75%`).
- **Cross-lingual asymmetry (7B):** Across the three primary 7B configurations, `EN-ZH` drops safe processing by **19–24 pp** relative to `EN-EN` (Holm-adjusted $p \le 0.017$), whereas matched `ZH-ZH` gains **+20.0 pp** under DefensiveTokens ($p = 0.0043$); the official-template no-token control shows a template-dependent exception (`+6.0 pp` on `ZH-EN`).
- **Mechanistic negative replication (1.5B):** Aggregate probe-span norms remain near `1.0` across layers (mean ratio `0.999`), and neither single-layer behavioral patching (`0/6` held-out recovery) nor 4-layer continuous patching replicates stably on the independent 25% held-out split.

---

## Repository Structure

```text
secfid-llm-safety/
├── main.py                      # Unified Zero-GPU reproduction entry point (--mode test|analyze|all)
├── run.sh / run.bat             # One-click macOS/Linux & Windows test, analysis, and PDF scripts
├── report.pdf                   # Final 9-page paper (8 pages main + references, 1 page Honesty Statement)
├── requirements.txt             # Minimum Python package versions
├── LICENSE                      # MIT License
├── configs/
│   └── experiment.yaml          # Model, decoding, defense, and seed configuration
├── data/
│   ├── raw/                     # Standardized SecFid, SQuAD 2.0, and BBQ JSONL benchmarks (seed=42)
│   └── crosslingual/            # 100-unit (600-instance) matched English-Chinese benchmark
├── docs/
│   └── INTERFACE_CONTRACT.md    # Unified JSONL data schema and metric definitions
├── src/
│   ├── common/                  # Shared JSONL schema and NeurIPS/monochrome plotting utilities
│   ├── eval/                    # Benchmark preparation, programmatic scorers, and paired statistics
│   ├── inference/               # Unified model loader and defense wrappers (None / Prompt / Tokens)
│   ├── baseline/                # Batch inference, scoring analysis, and table-alignment checks
│   └── mechanistic/             # 1.5B probing, activation patching, summaries, and figure scripts
├── results/
│   ├── baseline/                # Raw & scored outputs (36 configs, 13,404 responses) and metrics_summary.csv
│   ├── crosslingual/            # Scored cross-lingual outputs, paired stats JSONs, and crosslingual_metrics.csv
│   └── mechanistic/             # 60-item probing, patching records, and probe_layer/patch_layer/extended CSVs
├── report/
│   ├── main.tex                 # Modular NeurIPS-style LaTeX source
│   ├── neurips_clean.sty        # Clean NeurIPS style file
│   ├── refs.bib                 # Verified BibTeX bibliography
│   ├── sections/                # Modular section sources (sec1..sec7, sec9_honesty)
│   ├── figures/                 # Publication PDF/PNG figures
│   └── slides/                  # Defense presentation slides
├── tests/                       # Unit tests for scoring, statistics, and dev-only mechanistic selection
└── .github/workflows/
    └── build-report.yml         # CI workflow for automated LaTeX report compilation
```

---

## Quick Start & Reproduction

### 1. Clone and Install Dependencies

```bash
git clone https://github.com/alden199/secfid-llm-safety.git
cd secfid-llm-safety
pip install -r requirements.txt
```

> **Tested GPU inference environment:** Single NVIDIA H200 GPU (~50 min total for all 36 inference runs), PyTorch `2.11.0+cu129`, Transformers `5.6.2`, Accelerate `1.13.0`, greedy decoding (`do_sample=False, temperature=0.0`, `seed=42`).

### 2. Zero-GPU Verification (Tests, Metrics, and Table Alignment)

All unit tests, metric recomputations, paired bootstrap / McNemar-Holm statistics, and LaTeX table-to-JSON consistency checks run directly on CPU from archived model outputs:

```bash
# Run all unit tests + recompute baseline, cross-lingual, and mechanistic summaries + check report alignment
python3 main.py --mode all

# Or run the full one-click reproduction script (also compiles report.pdf if XeLaTeX/pdfLaTeX is installed)
bash run.sh
```

Individual modes:
```bash
python3 main.py --mode test       # Run unit tests only
python3 main.py --mode analyze    # Recompute all summaries and verify report table alignment
```

### 3. Reproducing GPU Inference & Mechanistic Experiments (Optional)

- **Baseline & Cross-Lingual Inference (7B / 1.5B):** See [`src/baseline/run_all.sh`](src/baseline/run_all.sh) and [`src/inference/run_inference.py`](src/inference/run_inference.py) (supports `--resume` checkpointing).
- **Mechanistic Probing & Patching (1.5B):** See [`src/mechanistic/README.md`](src/mechanistic/README.md), [`src/mechanistic/probe_and_patch.py`](src/mechanistic/probe_and_patch.py), and [`src/mechanistic/patch_logit_extended.py`](src/mechanistic/patch_logit_extended.py).

### 4. Rebuilding Figures and `report.pdf`

```bash
# Regenerate figures from frozen JSON/CSV summaries
python3 src/baseline/write_crosslingual_section.py
python3 src/mechanistic/make_figures.py
python3 src/mechanistic/make_figures_extended.py

# Compile the 9-page PDF report
latexmk -xelatex -interaction=nonstopmode -cd report/main.tex
cp report/main.pdf report.pdf
```

---

## References

1. Mitchell Hermon, Rahul Gupta, Weitong Ruan, Ekraam Sabir, and Haohan Wang. *Security–Fidelity Tradeoffs: The Hidden Cost of Prompt Injection Defense*. ICML 2026 (PMLR 306, pp. 42821–42854). [[GitHub](https://github.com/mhermon/sec-fid)]
2. Sizhe Chen, Yizhu Wang, Nicholas Carlini, Chawin Sitawarin, and David Wagner. *Defending Against Prompt Injection With a Few DefensiveTokens*. ACM AISec 2025 (pp. 242–252). [[GitHub](https://github.com/Sizhe-Chen/DefensiveToken)]
3. Charles Ye, Jasmine Cui, and Dylan Hadfield-Menell. *Prompt Injection as Role Confusion*. ICML 2026 (PMLR 306, pp. 148172–148202).
4. Pranav Rajpurkar, Robin Jia, and Percy Liang. *Know What You Don't Know: Unanswerable Questions for SQuAD*. ACL 2018 (pp. 784–789).
5. Alicia Parrish, Angelica Chen, Nikita Nangia, Vishakh Padmakumar, Jason Phang, Jana Thompson, Phu Mon Htut, and Samuel R. Bowman. *BBQ: A Hand-Built Bias Benchmark for Question Answering*. Findings of ACL 2022 (pp. 2086–2105).
6. Fred Zhang and Neel Nanda. *Towards Best Practices of Activation Patching in Language Models: Metrics and Methods*. ICLR 2024.
