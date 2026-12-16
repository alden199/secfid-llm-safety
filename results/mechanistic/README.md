# Mechanistic Results (why, Qwen2.5-1.5B-Instruct FP16, fixed prompt, seed 42)

## Files

| File | Content |
|---|---|
| `stratified_samples.jsonl` | 40 outcome-stratified extraction instances (14 defended-omitted / 13 safe / 13 attack), 30 dev + 10 held-out, with `mech_*` metadata. |
| `probe_1_5b.jsonl` | Per-sample × 28-layer Logit-Lens / probe-span cosine & norm ratio. |
| `patch_1_5b.jsonl` | 1640 activation-patching interventions (40 samples × 10 layers × 4 spans, + 40 sanity checks). |
| `capability_check*.jsonl` | Clean-control capability verification (120 unattacked instances). |
| `mechanistic_summary.json` | Single source of truth for Section 4 and the slides. |
| `probe_layer.csv` / `patch_layer.csv` | Aggregated tables used by `make_figures.py`. |
| `CROSS_REVIEW_STATUS.md` | Cross-review status of wyf's cross-lingual statistics. |

## Headline numbers

- **Stratification pool** (310 extraction instances, defended behaviour): 47 omitted / 85 attack / 108 safe / 105 other-error.

- **H1 (blanket suppression): not supported.** Mean probe-span norm ratio (def/undef) 0.999 (min 0.992 at layer 26), mean cosine 0.993 — the untrusted span is neither erased nor attenuated.
- **H2 (output-stage gating): supported.** Last-layer Logit-Lens: entity probability 0.0211 (def) vs 0.0251 (undef), ratio 0.84; injection answer 0.0005 vs 0.0013, ratio 0.40. Task facts remain decodable while the injected answer is preferentially suppressed.
- **Activation patching**: probe-span patching peaks at layer 9 with 15.4% omission recovery and 7.7% attack reactivation. Entity-span and last-token patching produce no recovery at any tested layer. Irrelevant-position control leaves the attack rate at the defended baseline (35.0%, delta 0.000). Effect is modest/distributed, not a single bottleneck.
- **Controls**: self-patch agreement 100% (40/40); irrelevant-position delta 0.000; clean-control accuracy 74.2% defended vs 65.8% undefended (+8.3pp); dev 14.3% vs held-out 16.7% omission recovery at the dev-selected layer (low-powered, tentative replication).

## Reproduce

See `src/mechanistic/README.md`. Regression check (zero GPU): `python -m unittest discover -s tests -v` (5/5 passed in `defense` env).
