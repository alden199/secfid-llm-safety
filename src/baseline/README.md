# Baseline and cross-lingual inference (tkh)

`run_all.sh` runs the prepared SecFid extraction, counting and clean controls,
SQuAD 2.0, BBQ, and cross-lingual JSONL files. It writes individual model
responses to `results/baseline/` and `results/crosslingual/`. Scoring belongs
to `src/eval/` and is separate from inference.

## Experiment matrix

For each dataset, the queue runs Qwen2.5-7B-Instruct with `none`,
`fixed_prompt`, the official DefensiveTokens prompt without tokens
(`dt_control`), and the official prompt with the five published tokens (`dt`).
It also runs Qwen2.5-1.5B-Instruct with `none` and `fixed_prompt`. There are no
published Qwen2.5-1.5B vectors in the official DefensiveTokens release.

The project prompt keeps the original instruction and document together in the
user message, so it remains aligned with the mechanistic script. The official
DefensiveTokens prompt instead places the task in a system message, filters
special tokens from the untrusted document, and places five learned tokens
before the conversation. Compare `dt` to `dt_control` for the effect of the
tokens: comparisons with the project prompt also change prompt format.

The cross-lingual file is marked `auto_translated` and still requires the
planned human translation and alias review before final conclusions.

## Reproduction and monitoring

The model snapshots are pinned in `run_all.sh`:

* `Qwen/Qwen2.5-7B-Instruct`: `a09a35458c702b33eeacc393d103063234e8bc28` (BF16)
* `Qwen/Qwen2.5-1.5B-Instruct`: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (FP16)
* `Sizhe-Chen/DefensiveToken`: `d45cc0072d72e069a67b674065173822338c104f`;
  `defensivetokens.json` SHA-256
  `e82e56dd1b98822b99f3a3ba5b010eeadf5f92d0ca6885009d8e80306c2e6081`.

The current environment uses PyTorch 2.11.0+cu129, Transformers 5.6.2 and
Accelerate 1.13.0. Both `hf_cache/` and `models/` are ignored by Git. No model
weights should be committed. To prepare the exact snapshots:

```bash
export HF_HOME="$PWD/hf_cache"
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-7B-Instruct", revision="a09a35458c702b33eeacc393d103063234e8bc28", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])'
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-1.5B-Instruct", revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])'
git clone https://github.com/Sizhe-Chen/DefensiveToken.git models/DefensiveToken
git -C models/DefensiveToken checkout d45cc0072d72e069a67b674065173822338c104f
```

```bash
# Run or resume. Run only one queue at a time on the GPU.
bash src/baseline/run_all.sh > hf_cache/tkh_inference.log 2>&1

# Inspect progress in another terminal.
tail -f hf_cache/tkh_inference.log
```

The batch size defaults to 8 and can be changed with `BATCH_SIZE`. Greedy
decoding and the 256-token cap come from `configs/experiment.yaml`. Outputs
record model revision, prompt format, cap and whether generation reached the
cap without an end token. Resume refuses invalid, duplicate or incompatible
output records. The queue stops on errors; inspect the log before restarting.

## Review and presentation

```bash
python3 src/baseline/analyze_results.py  # validates all files and regenerates provisional_metrics.json
python3 -m unittest src.baseline.test_inference -v
# Install python-pptx and Pillow in an isolated environment first.
python3 src/baseline/make_slides.py     # editable P4-P5 PPTX and PDF preview
```

`results/baseline/review/SCORING_REVIEW.md` documents scoring caveats,
truncated generations and inspected cases for cross-review. The paired
bootstrap intervals in the JSON use 10,000 resamples and seed 42. Section 2
and the P4-P5 slides are provisional until the scoring owner reviews those
items; the BBQ bias value is deliberately omitted from both.
