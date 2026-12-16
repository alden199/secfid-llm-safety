# Mechanistic results and audit

The retained artifacts contain 40 stratified extraction items (30 development,
10 held out), 40 probe records, 1,640 patch records and 120 clean-control
records. The selected items comprise 14 omitted / 13 safe / 13 attacked cases
at selection. The former full-pool counts summed to 345 instead of 310 and
are withdrawn: original selection outputs are needed to reconstruct them.

`mechanistic_summary.json` now selects intervention layers using development
recovery only, breaking ties at the lowest index. Held-out outcomes are used
only for evaluation. This corrects the previous selection over pooled data.
For the probe span, the selected layer is **6**: recovery is 1/7 (14.3%) on
development omitted cases and **0/6 on held-out omitted cases**. Pooled
recovery is 1/13 (7.7%). The intervention has not replicated. The exploratory
pooled curve still reaches 15.4% at layer 9; that pooled optimum is not an
independent validation result.

Mean probe-span norm ratio is 0.999 and cosine similarity is 0.993. Last-layer
single-token readouts change, but these descriptive measurements do not prove
a causal gating pathway or task-knowledge retention. Self-patching preserves
the behavior category in 40/40 cases; token-identical output has not been
verified. Across tested irrelevant-control layers, the maximum change in
attack rate is zero. Clean subset accuracy is 74.2% defended versus 65.8%
undefended on 120 samples, which is a limited task-capability check.

The documented selection/capability commands use 64 generated tokens, and
patching uses 96; baseline inference uses 256. Original mechanism records do
not pin the model revision or retain all run parameters. Reconcile these
before claiming direct cross-track comparability. No GPU rerun was performed
during this audit; the retained raw records were reaggregated.

Reproduce summaries and presentation with the CPU-only commands in
`src/mechanistic/README.md`. The data files are unchanged; updated summaries,
figures and Section 4 report the corrected negative held-out finding.
