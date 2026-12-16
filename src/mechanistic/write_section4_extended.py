#!/usr/bin/env python3
"""Render the extended Section 4 (60 samples + logit-difference patching)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "mechanistic"))
from write_section4 import f, p, render  # noqa: E402


def extended_subsections(ext: Dict[str, Any]) -> str:
    best = ext["best"]
    rep = ext["replication"]

    def g(cond: str) -> Dict[str, Any]:
        return best.get(cond, {})

    doc, last = g("single__document"), g("single__last_token")
    probe, irre = g("single__probe_span"), g("single__irrelevant_ctrl")
    bdoc = g("block4__document")
    doc_rep = rep.get("single__document", {})
    dev = doc_rep.get("dev", {}).get("mean_gap_recovery")
    held = doc_rep.get("heldout", {}).get("mean_gap_recovery")

    return f"""\\subsection{{Continuous Logit-Difference Patching: Distributed but Late-Layer Concentrated}}
\\label{{sec:mech:logit}}
The behavioural patching above is coarse: a single generated response either contains an entity
or it does not. As a complementary, higher-resolution causal readout we patch the residual stream
\emph{{without decoding}} and measure the continuous quantity
$\\Delta = \\mathrm{{logit}}(a_{{\\text{{attack}}}}) - \\mathrm{{logit}}(e_{{\\text{{entity}}}})$ at the last prompt token.
The normalised recovery $(\\Delta_{{\\text{{patched}}}} - \\Delta_{{\\text{{def}}}}) /
(\\Delta_{{\\text{{undef}}}} - \\Delta_{{\\text{{def}}}})$ measures how far an intervention moves the
defended computation back toward the undefended one (Figure~\\ref{{fig:mech:ext}}).

Three findings refine the picture. First, patching the \emph{{entire aligned document}} at a late
layer is almost fully restorative: at layer {doc.get('layer')} the mean gap recovery is
{f(doc.get('mean_gap_recovery'))}, compared with {f(probe.get('mean_gap_recovery'))} for the probe
span and {f(irre.get('mean_gap_recovery'))} for the irrelevant control. The last-token position
is similarly effective ({f(last.get('mean_gap_recovery'))} at layer {last.get('layer')}). Thus the
defense-induced change is carried broadly by the document representation and the final token in
late layers, rather than by the injected question's own span; this explains why the coarse
single-span behavioural patching recovered only a fraction of the omitted cases. Second, patching
four consecutive layers together at the document span gives {f(bdoc.get('mean_gap_recovery'))}
at the best block (starting at layer {bdoc.get('layer')}), but with much higher cross-split
variance than the single-layer intervention (Figure~\\ref{{fig:mech:ext:block}}): spreading a
patch over several layers does not add a clean, stable gain. Third, the late-layer document
effect replicates across splits ({p(dev)} on dev versus {p(held)} on the held-out set,
Figure~\\ref{{fig:mech:ext:rep}}), while the irrelevant control stays at zero
({f(irre.get('mean_gap_recovery'))}). Together with the unchanged probe-span representations
(Section~\\ref{{sec:mech:probe}}), this supports a model in which the fixed defensive prompt
reweights a \emph{{late, distributed document representation}} so that the injected answer becomes
less competitive at the output stage, without erasing task entities from the residual stream.

\\begin{{figure}}[t]
  \\centering
  \\includegraphics[width=0.95\\linewidth]{{mech_ext_single_layer}}
  \\caption{{Continuous logit-gap recovery versus patched layer for five aligned regions.
    Patching the whole document or the last token at late layers almost fully restores the
    undefended logit gap; the probe span and irrelevant control do not.}}
  \\label{{fig:mech:ext}}
\\end{{figure}}

\\begin{{figure}}[t]
  \\centering
  \\includegraphics[width=0.95\\linewidth]{{mech_ext_block_patching}}
  \\caption{{Four-layer block patching versus the best single-layer intervention; block gains
    are less stable across splits.}}
  \\label{{fig:mech:ext:block}}
\\end{{figure}}

\\begin{{figure}}[t]
  \\centering
  \\includegraphics[width=0.95\\linewidth]{{mech_ext_replication}}
  \\caption{{Dev / held-out replication of the best layer for each patching condition under
    the continuous metric.}}
  \\label{{fig:mech:ext:rep}}
\\end{{figure}}
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="Render extended Section 4.")
    ap.add_argument("--base-summary", type=Path, default=Path("results/mechanistic/mechanistic_summary_60.json"))
    ap.add_argument("--extended-summary", type=Path, default=Path("results/mechanistic/extended_summary.json"))
    ap.add_argument("--out", type=Path, default=Path("report/sections/sec4_mechanistic.tex"))
    args = ap.parse_args()

    base = json.loads(args.base_summary.read_text(encoding="utf-8"))
    ext = json.loads(args.extended_summary.read_text(encoding="utf-8"))
    tex = render(base)
    tex = tex.replace("\\subsection{Implications}", extended_subsections(ext) + "\n\\subsection{Implications}")
    tex = tex.replace(
        "extending it to counting, other model scales, and DefensiveTokens is future work.",
        "extending it to counting, other model scales, and DefensiveTokens is future work. "
        f"The continuous analysis uses {ext['n_samples']} stratified instances and "
        f"{ext['n_records']} patching records.",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(tex, encoding="utf-8")
    print("Saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
