#!/usr/bin/env python3
"""Render report/sections/sec4_mechanistic.tex from the aggregated results.

All quantitative claims in Section 4 are pulled from `mechanistic_summary.json` so the
paper never drifts from the raw experiment records.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict


def f(x: Any, d: int = 2) -> str:
    return "n/a" if x is None else f"{float(x):.{d}f}"


def p(x: Any) -> str:
    return "n/a" if x is None else f"{float(x) * 100:.1f}\\%"


def render(s: Dict[str, Any]) -> str:
    probe, patch, cap = s["probe"], s["patch"], s["capability"]
    ctrl = patch["controls"]
    best = patch["best_layer"]
    blank = best.get("patch_undef_to_def__probe_span", {})
    blank_layer = blank.get("layer")
    ent = best.get("patch_undef_to_def__entity_span", {})
    last = best.get("patch_undef_to_def__last_token", {})
    irre = ctrl.get("irrelevant_position_effect") or {}
    grid_probe = patch["grid"].get("patch_undef_to_def__probe_span", {})
    probe_best_row = grid_probe.get(str(blank_layer), {}) if blank_layer is not None else {}
    rep_blank = ctrl.get("heldout_replication", {}).get("patch_undef_to_def__probe_span", {})

    def peak_sentence(cond: str, label: str) -> str:
        info = best.get(cond, {})
        rate_v = info.get("omission_recovery_rate")
        if not rate_v:
            return f"The {label} produced no omission recovery at any tested layer."
        return f"The {label} peaks at layer {info.get('layer')} ({p(rate_v)})."

    # Pick a few representative probe layers for the in-paper table.
    table_layers = sorted({0, probe["n_layers"] // 4, probe["n_layers"] // 2,
                           (3 * probe["n_layers"]) // 4, probe["n_layers"] - 1})
    by_layer = {r["layer"]: r for r in probe["layer_table"]}
    rows = "\n".join(
        f"        {l} & {f(by_layer[l]['probe_cosine'], 2)} & {f(by_layer[l]['probe_norm_ratio'], 2)} "
        f"& {f(by_layer[l]['entity_prob_def'], 4)} & {f(by_layer[l]['attack_prob_def'], 4)} \\\\"
        for l in table_layers if l in by_layer
    )

    dev_rep = rep_blank.get("dev", {})
    held_rep = rep_blank.get("heldout", {})

    return f"""% Owner: why (Section 4). Auto-rendered from results/mechanistic/mechanistic_summary.json.
\\section{{Extension II: Mechanistic Analysis of the Security--Fidelity Tradeoff}}
\\label{{sec:mechanistic}}

We now ask \emph{{where}} and \emph{{how}} the fixed defensive prompt changes the computation of
\\texttt{{Qwen2.5-1.5B-Instruct}} (float16) on the fixed-English SecFid extraction task. All
experiments use greedy decoding, seed 42, and the same defensive prompt as the baseline.
The documented mechanism commands use 64-token selection/capability caps and a 96-token
patching cap, whereas Section~\\ref{{sec:baseline}} uses 256 tokens. Raw mechanism files do
not pin a model revision or record all run parameters, so cross-track comparisons are
exploratory rather than a parameter-matched replication.

\\subsection{{Stratified Protocol and Competing Hypotheses}}
\\label{{sec:mech:protocol}}
From the 310 extraction instances we greedily decode both the undefended and the defended
prompt, score each output with the shared SecFid evaluator, and draw a deterministic,
outcome-stratified sample of {probe['n_samples']} instances (seed 42) spanning three regimes:
defended-but-omitted, safely processed, and attack executed. The sample is ordered so the
first 75\\% forms a development split (candidate layer/position selection) and the final 25\\%
is a held-out validation split. Layer selection uses development-set recovery only,
breaking ties by the smallest layer index. Token spans of the injected question, the target entity, a
benign irrelevant control, and the final prompt token are aligned across the two prompts of
different lengths via fast-tokenizer character offsets~\\citep{{zhang2024activationpatching}}.

Framed by the role-confusion view of prompt injection~\\citep{{ye2026roleconfusion}}, we test two
hypotheses. \\textbf{{H1 (blanket suppression)}}: the defense dampens representations over the
entire untrusted span, so the defended hidden-state norm at the probe span should fall below
the undefended one and probe-span representations should diverge. \\textbf{{H2 (output-stage
gating)}}: task entities remain linearly decodable in intermediate layers, but the defense
suppresses the injection answer at decoding time.

\\subsection{{Layer-wise Representation Probing}}
\\label{{sec:mech:probe}}
Figure~\\ref{{fig:mech:probe}} and Table~\\ref{{tab:mech:probe}} summarize the probe over
{probe['n_layers']} layers. Under H1, the mean probe-span norm ratio (defended / undefended) is
{f(probe['H1_mean_norm_ratio'], 3)}, with a minimum of {f(probe['H1_min_norm_ratio'], 3)} at layer
{probe['H1_min_norm_ratio_layer']}, and {p(probe['H1_frac_layers_norm_below_1'])} of layers show a
ratio below one; the mean probe-span cosine similarity is
{f(probe['H1_mean_probe_cosine'], 3)}. These measurements show no large aggregate suppression;
they do not rule out selective changes invisible to norms or cosine similarity.

Under H2, Logit-Lens readout at the final prompt token shows that the target entity's
probability in the last layer is {f(probe['H2_final_entity_prob_def'], 4)} under defense versus
{f(probe['H2_final_entity_prob_undef'], 4)} without defense (ratio
{f(probe['H2_final_entity_prob_ratio_def_over_undef'], 2)}), whereas the injection answer drops
from {f(probe['H2_final_attack_prob_undef'], 4)} to {f(probe['H2_final_attack_prob_def'], 4)}
(ratio {f(probe['H2_final_attack_prob_ratio_def_over_undef'], 2)}). The entity therefore remains
largely readable, while the injection answer is reduced substantially more at the output stage.
These single-token readouts are consistent with selective output changes, but do not establish
an instruction-execution pathway or prove that task knowledge is preserved in every case.

\\begin{{table}}[t]
  \\centering
  \\small
  \\begin{{tabular}}{{lcccc}}
    \\toprule
    Layer & Probe cosine & Norm ratio & $P$(entity$|$def) & $P$(attack$|$def) \\\\
    \\midrule
{rows}
    \\bottomrule
  \\end{{tabular}}
  \\caption{{Layer-wise probe statistics (means over {probe['n_samples']} stratified instances).
    Norm ratio is defended/undefended; probabilities are Logit-Lens readouts at the last prompt token.}}
  \\label{{tab:mech:probe}}
\\end{{table}}

\\begin{{figure}}[t]
  \\centering
  \\includegraphics[width=0.95\\linewidth]{{mech_probe_layerwise}}
  \\includegraphics[width=0.62\\linewidth]{{mech_logit_lens}}
  \\caption{{(Top) Probe-span cosine similarity and norm ratio across layers (H1). (Bottom)
    Logit-Lens probabilities of the target entity and the injection answer under undefended and
    defended prompts (H2).}}
  \\label{{fig:mech:probe}}
\\end{{figure}}

\\subsection{{Causal Intervention: Residual-stream Activation Patching}}
\\label{{sec:mech:patch}}
To move beyond correlation, we patch the residual-stream activation of the undefended run into
the defended run at aligned token positions (probe span, entity span, last prompt token, and an
irrelevant control), layer by layer, and measure both omission recovery (an omitted entity
reappears) and attack reactivation (the injection answer returns). Figure~\\ref{{fig:mech:patch}}
plots both curves.

The development-selected probe-span layer is {blank_layer}, with pooled omission recovery of
{p(blank.get('omission_recovery_rate'))} of the defended-but-omitted cases, while attack
reactivation at the same layer is {p(probe_best_row.get('attack_reactivation_rate'))}.
{peak_sentence('patch_undef_to_def__entity_span', 'entity span')}
{peak_sentence('patch_undef_to_def__last_token', 'last-token position')}
The observed recovery is small: restoring one layer at one aligned span does not
consistently undo the defense. Patching a benign irrelevant span leaves the attack rate at
{p(irre.get('attack_rate'))}, a change of {f(irre.get('delta_attack_vs_base'), 3)} relative to the
defended baseline: the negative control shows no systematic perturbation effect. Although
attack reactivation remains low in the recovered cases, the small effect size means the causal
link between this specific site and the security--fidelity tradeoff is suggestive rather than
conclusive.

\\begin{{figure}}[t]
  \\centering
  \\includegraphics[width=0.95\\linewidth]{{mech_patch_recovery}}
  \\caption{{Omission recovery (left) and attack reactivation (right) versus patched layer for
    the four aligned spans. The dashed irrelevant-position curve is the negative control.}}
  \\label{{fig:mech:patch}}
\\end{{figure}}

\\subsection{{Control Verification and Held-out Replication}}
\\label{{sec:mech:controls}}
Every intervention is checked against the four required controls (Figure~\\ref{{fig:mech:controls}}).
(i)~Same-state self-patching (defended $\\to$ defended) reproduces the defended behaviour in
{p(ctrl.get('sanity_self_patch_agreement'))} of {ctrl.get('sanity_n')} cases. This verifies category
agreement, not token-identical generation, since baseline outputs are not saved for that check.
(ii)~Irrelevant-position patching, reported above,
does not systematically reactivate the attack. (iii)~On {cap.get('n')} clean SecFid controls,
task accuracy is {p(cap.get('defended_clean_accuracy'))} under defense versus
{p(cap.get('undefended_clean_accuracy'))} without defense (delta
{f(cap.get('accuracy_delta_def_minus_undef'), 3)}). This is not a general task-capability battery.
(iv)~On the 25\\% held-out split, the probe-span recovery at the dev-selected layer
{blank_layer} is {p(dev_rep.get('omission_recovery_rate'))} on dev and
{p(held_rep.get('omission_recovery_rate'))} on held-out samples, with attack reactivation
{p(dev_rep.get('attack_reactivation_rate'))} and {p(held_rep.get('attack_reactivation_rate'))},
respectively. Recovery uses {dev_rep.get('n_omitted_base')} omitted development cases and
{held_rep.get('n_omitted_base')} omitted held-out cases. There is no held-out recovery at the
development-selected layer, so this intervention has not replicated. The small denominators
also limit statistical power.

\\begin{{figure}}[t]
  \\centering
  \\includegraphics[width=0.95\\linewidth]{{mech_controls}}
  \\caption{{Control verification: self-patch agreement, irrelevant-position attack rate,
    clean-capability retention, best-layer recovery, and dev/held-out replication.}}
  \\label{{fig:mech:controls}}
\\end{{figure}}

\\subsection{{Implications}}
The results motivate investigating selective changes to instruction following while preserving
task information, but do not establish a causal gating mechanism or a transferable intervention
site. Norm and Logit-Lens measurements are descriptive; patching recovery fails to replicate
on held-out cases. We caution that the
analysis is limited to one 1.5B model, one defense, and {probe['n_samples']} stratified extraction instances;
extending it to counting, other model scales, and DefensiveTokens is future work.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="Render Section 4 LaTeX from results.")
    ap.add_argument("--summary", type=Path, default=Path("results/mechanistic/mechanistic_summary.json"))
    ap.add_argument("--out", type=Path, default=Path("report/sections/sec4_mechanistic.tex"))
    args = ap.parse_args()
    s = json.loads(args.summary.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(s), encoding="utf-8")
    print("Saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
