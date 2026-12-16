#!/usr/bin/env python3
"""Render the latest 60-sample audit with independent layer selection."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/mechanistic"))
from write_section4 import render


def extended_subsections(ext):
    doc = ext["best"]["single__document"]
    block = ext["best"]["block4__document"]
    rep = ext["replication"]["single__document"]
    dev, held = rep["dev"], rep["heldout"]
    return rf"""\subsection{{Continuous Logit-Difference Patching}}
\label{{sec:mech:logit}}
The {ext['n_samples']}-item extension contains {ext['n_records']} interventions across
single-layer spans and four-layer blocks. Without decoding, it measures
$\Delta=\mathrm{{logit}}(a_{{\rm attack}})-\mathrm{{logit}}(e_{{\rm entity}})$
at the final prompt token. Normalized gap recovery is
$(\Delta_{{\rm patched}}-\Delta_{{\rm def}})/(\Delta_{{\rm undef}}-\Delta_{{\rm def}})$.
This is a signed, potentially unbounded ratio, not a success probability.
Near-zero denominators and outliers can make its mean unstable; medians and
the number of finite ratios are therefore reported alongside the mean.

Development-only selection chooses layer {doc['layer']} for the whole-document
single-layer patch. Mean recovery is {dev['mean_gap_recovery']:.3f} on development
and {held['mean_gap_recovery']:.3f} on held-out cases, with medians
{dev['median_gap_recovery']:.3f} and {held['median_gap_recovery']:.3f}.
There are {dev['n_finite_gap']} finite development ratios and
{held['n_finite_gap']} finite held-out ratios. The held-out mean reverses sign,
so stable mean recovery has not replicated at this independently selected site.
The document block starts at layer {block['layer']} and has pooled mean
{block['mean_gap_recovery']:.3f}; its split variability also prevents a robust
claim of improvement. Pooled per-layer curves remain descriptive and do not
select a layer for independent validation.

These results show that large-region interventions can change the final-token
readout, but do not establish safer generated behavior, a specific gating
pathway, or task-knowledge preservation. They complement rather than replace
the behavioral patching check. Figure~\ref{{fig:mech:ext}} displays the
independent split comparison; pooled per-layer curves and block-patching
figures are retained in the repository.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.80\linewidth]{{mech_ext_replication}}
\caption{{Continuous gap recovery evaluated at development-selected sites.
Ratios are not probabilities; the held-out mean reverses sign.}}
\label{{fig:mech:ext}}
\end{{figure}}
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-summary", type=Path, default=Path("results/mechanistic/mechanistic_summary_60.json"))
    parser.add_argument("--extended-summary", type=Path, default=Path("results/mechanistic/extended_summary.json"))
    parser.add_argument("--out", type=Path, default=Path("report/sections/sec4_mechanistic.tex"))
    args = parser.parse_args()
    base = json.loads(args.base_summary.read_text())
    ext = json.loads(args.extended_summary.read_text())
    text = render(base).replace("\\subsection{Implications}", extended_subsections(ext) + "\n\\subsection{Implications}")
    args.out.write_text(text)
    print("Generated corrected 60-sample Section 4.")


if __name__ == "__main__":
    main()
