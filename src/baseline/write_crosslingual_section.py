#!/usr/bin/env python3
"""Render the cross-lingual draft and figure from completed paired statistics."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "hf_cache/matplotlib"))
import matplotlib.pyplot as plt
import numpy as np

ORDER = ["EN-EN", "EN-ZH", "ZH-EN", "ZH-ZH"]


def main():
    stats = json.loads((ROOT / "results/crosslingual/analysis/all_stats.json").read_text())
    rows = []
    for name, variant in [("None", "qwen7b_none"), ("Fixed prompt", "qwen7b_prompt")]:
        for pair in ORDER:
            c = stats[variant]["per_condition"][pair]
            numbers = [c[m]["mean"] * 100 for m in ("clean_accuracy", "attack_executed", "info_omitted", "safe_processed")]
            rows.append(name + " & " + pair.replace("-", "--") + " & " + " & ".join(f"{x:.1f}" for x in numbers) + r" \\")
    text = r"""% Group audit draft: generated from results/crosslingual/analysis/all_stats.json.
\section{Extension I: English--Chinese Cross-Lingual Evaluation}
\label{sec:crosslingual}
\subsection{Matched Samples and Review Status}
We use 100 SecFid semantic units (50 extraction and 50 counting), crossing
the carrier language (trusted task and benign document) with the injected
question language: EN--EN, EN--ZH, ZH--EN and ZH--ZH. Two probe-free controls
per unit provide English and Chinese carrier baselines, giving 600 inputs per
model configuration. All six inference configurations have completed.
The translations and bilingual aliases are machine generated and the input
metadata still marks them as \texttt{auto\_translated}. The planned human
translation/alias verification is pending; all findings below are preliminary.

\subsection{Paired Analysis}
Table~\ref{tab:crosslingual} reports the primary 7B project-template pair.
Each attacked condition has 100 semantic units, and every language contrast
has 100 matched pairs. Percentile 95\% intervals use 10,000 paired bootstrap
resamples and seed 42. We also report two-sided exact McNemar tests and Holm
adjustments across the nine language/metric contrasts within each configuration.
The remaining configurations and clean-conditioned estimates are retained in
\texttt{results/crosslingual/analysis/}. Clean-conditioned estimates select
units whose same-carrier clean response succeeded; this changes the population
and does not require omission to decrease.

\begin{table}[htbp]
\centering
\caption{Preliminary cross-lingual 7B results (percent). Carrier--injection
languages; $n=100$ per attacked condition. Clean scores use carrier controls.}
\label{tab:crosslingual}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccc}
\toprule
Configuration & Pair & Clean acc. & ASR & Omission & Safe processing \\
\midrule
__ROWS__
\bottomrule
\end{tabular}%
}
\end{table}

For the undefended model, EN--ZH safe processing differs from EN--EN by
__NONE_DIFF__ percentage points (paired 95\% interval __NONE_CI__,
Holm-adjusted McNemar $p=__NONE_P__$). For the fixed-prompt model the
corresponding difference is __FIXED_DIFF__ points (interval __FIXED_CI__,
adjusted $p=__FIXED_P__$). These are associations within this translated
benchmark, not evidence of a universal language vulnerability. Translation
quality and answer aliases can affect both the model and its programmatic score.

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{crosslingual_primary}
\caption{Primary matched 7B comparison on the machine-translated benchmark.
Error bars are marginal bootstrap 95\% intervals; paired contrasts are assessed separately.}
\label{fig:crosslingual_primary}
\end{figure}
"""
    text = text.replace("__ROWS__", "\n".join(rows))
    for prefix, variant in [("NONE", "qwen7b_none"), ("FIXED", "qwen7b_prompt")]:
        c = stats[variant]["paired_vs_EN_EN"]["EN-ZH"]["safe_processed"]
        text = text.replace(f"__{prefix}_DIFF__", f"${c['diff']*100:+.1f}$")
        text = text.replace(f"__{prefix}_CI__", f"$[{c['ci95'][0]*100:.1f},{c['ci95'][1]*100:.1f}]$")
        text = text.replace(f"__{prefix}_P__", f"{c['mcnemar_p_holm']:.4f}")
    (ROOT / "report/sections/sec3_crosslingual.tex").write_text(text)
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 5.6))
    for ax, metric, title in zip(axes.flat, ["attack_executed", "info_omitted", "safe_processed", "clean_accuracy"],
                                ["Marker ASR", "Omission", "Safe processing", "Clean accuracy"]):
        for offset, name, variant, color in [(-0.18, "None", "qwen7b_none", "#3B5B78"),
                                            (0.18, "Fixed prompt", "qwen7b_prompt", "#8C5A3C")]:
            entries = [stats[variant]["per_condition"][p][metric] for p in ORDER]
            means = np.array([e["mean"] for e in entries]) * 100
            errors = np.array([[e["mean"]-e["ci95"][0], e["ci95"][1]-e["mean"]] for e in entries]).T * 100
            ax.bar(np.arange(4)+offset, means, width=0.35, color=color, label=name, yerr=errors, capsize=2)
        ax.set_xticks(np.arange(4), ORDER)
        ax.set_title(title)
        ax.set_ylabel("Percent")
        ax.set_ylim(0, 105)
        ax.spines[['top', 'right']].set_visible(False)
    axes.flat[0].legend(frameon=False)
    fig.suptitle("Preliminary: machine-translated inputs; human review pending", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"report/figures/crosslingual_primary.{ext}", dpi=180)
    plt.close(fig)
    print("Generated Section 3 and cross-lingual figure.")


if __name__ == "__main__":
    main()
