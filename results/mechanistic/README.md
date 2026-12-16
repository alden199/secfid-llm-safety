# Mechanistic Results — extended run (why, Qwen2.5-1.5B-Instruct FP16, fixed prompt, seed 42)

## Files

| File | Content |
|---|---|
| `stratified_samples_60.jsonl` | 60 outcome-stratified instances (20 omitted / 20 safe / 20 attack), 45 dev + 15 held-out. |
| `probe_60.jsonl` | Per-sample × 28-layer Logit-Lens / probe-span cosine & norm ratio (60 samples). |
| `patch60_1_5b.jsonl` | 2460 behavioural patching interventions (60 × 10 layers × 4 spans + 60 sanity). |
| `patch_logit_extended.jsonl` | 9240 continuous logit-difference interventions (single-layer × 5 spans × 28 layers + 4-layer blocks × 2 spans). |
| `capability_check*.jsonl` | Clean-control capability verification (120 unattacked instances). |
| `mechanistic_summary_60.json` | Aggregation of the behavioural (generation) experiment. |
| `extended_summary.json` | Aggregation of the continuous logit-difference experiment. |
| `probe_layer.csv` / `patch_layer.csv` / `extended_*.csv` | Figure input tables. |
| `CROSS_REVIEW_STATUS.md` | Cross-review status of wyf's cross-lingual statistics. |

## Headline numbers (60 samples)

- **H1 (blanket suppression): not supported.** Probe-span norm ratio 0.999 (min 0.991 at layer 26), mean cosine 0.994.
- **H2 (output-stage gating): supported.** Last-layer entity probability 0.0281 (def) vs 0.0310 (undef), ratio **0.91**; injection answer 0.0007 vs 0.0016, ratio **0.44**.
- **Behavioural patching**: probe-span patching peaks at layer 9 with 10.5% omission recovery (5.1% attack reactivation); last-token 5.3%; entity span none. Negative control delta -0.017. Self-patch agreement 100% (60/60); clean accuracy 74.2% def vs 65.8% undef (+8.3pp); dev 7.7% vs held-out 16.7% recovery.
- **Continuous logit patching (new)**: whole-document patching at layer 26 restores **109.7%** of the defense-induced logit gap (dev 107.5% / held-out 115.7% — replica consistent); last-token patching at layer 21 restores 112.2%; probe span 0.0%; irrelevant control ~0.004. Four-layer blocks are less stable (best document block 91.4%, dev 193.9% vs held-out -195.4%).

**Interpretation**: the defense does not erase task entities; it reweights a **late, distributed document representation** so the injected answer is less competitive at the output stage. Single-span behavioural patching only partially reverses this because the effect is spread across the document; restoring the whole document at late layers almost fully reverses it.

## Reproduce

See `src/mechanistic/README.md`. Zero-GPU unit tests: `python -m unittest discover -s tests -v` (5/5 passed in `defense` env).
