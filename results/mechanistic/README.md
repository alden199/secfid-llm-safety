# Mechanistic results: retained experiments and corrected audit

The original 40-sample experiment is retained. The latest report uses the
60-sample extension: 20 samples in each selection stratum, 45 development and
15 held-out items; 60 probe records, 2,460 behavioral patch records and 9,240
continuous patch records. Capability checks retain 120 clean controls.

Both summaries select layers using development outcomes only, breaking ties
at the lowest layer index. This fixes the prior use of held-out outcomes in
selection. The development-selected 60-sample behavioral probe-span layer is
6: recovery is 1/13 development omitted cases and 0/6 held-out omitted cases;
pooled recovery is 1/19 (5.3%). It has not replicated. Historical 40-sample
recovery at its development-selected layer is 1/7 versus 0/6.

For the continuous whole-document intervention, development selection chooses
layer 27. Mean normalized gap recovery is 1.9385 on development and -1.9535
on held-out cases; medians are 1.08135 and 0.4648. There are 42 finite
development ratios and 15 held-out ratios. The signed ratio may be negative
or exceed one and is sensitive to small denominators and outliers. Stable
mean recovery has not replicated; it does not establish safer generation or
a causal instruction-gating pathway.

Self-patching preserves the behavior category in 60/60 cases, but token-identical
output has not been verified. The maximum attack-rate change across tested
irrelevant-control layers is 1.67 percentage points. Clean-subset accuracy is
74.2% defended versus 65.8% undefended on 120 items, which is not a general
capability battery. The source's old pool counts summed to 345 rather than
310 and are withdrawn pending original selection-log verification.

The documented mechanism commands use 64/96-token caps, versus 256 for the
baseline. Original raw records do not retain complete revisions or run
parameters. These must be reconciled before claiming parameter-matched
cross-track replication. This audit reaggregates retained records and does
not rerun GPU inference.

CPU reproduction (from the repository root):

```bash
python3 src/mechanistic/summarize.py --probe results/mechanistic/probe_60.jsonl --patch results/mechanistic/patch60_1_5b.jsonl --samples results/mechanistic/stratified_samples_60.jsonl --capability results/mechanistic/capability_check_summary.json --out-json results/mechanistic/mechanistic_summary_60.json --out-dir results/mechanistic
python3 src/mechanistic/summarize_extended.py
python3 src/mechanistic/make_figures.py --summary results/mechanistic/mechanistic_summary_60.json
python3 src/mechanistic/make_figures_extended.py
python3 src/mechanistic/write_section4_extended.py
# With python-pptx installed:
python3 src/mechanistic/make_slides.py
```
