# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Best-use tracks: none
- Team lead: @Toasterson
- Branch of the public fork that holds the final code: `high-grug`
- Public checkpoint: [toasterson/high-grug-gpt-oss-20b-v0.3](https://huggingface.co/toasterson/high-grug-gpt-oss-20b-v0.3)
- Public dataset: [toasterson/high-grug-prose-corpus](https://huggingface.co/datasets/toasterson/high-grug-prose-corpus)
- Public writeup: [toasterson/high-grug-halo-writeup](https://huggingface.co/spaces/toasterson/high-grug-halo-writeup)
- Public X post: [x.com/TheRealToaster/status/2131116713353617554](https://x.com/TheRealToaster/status/2131116713353617554)

## What changed and why

Stock `openai/gpt-oss-20b` splits Unicode Egyptian hieroglyphs into 3–4 byte tokens each and cannot reliably encode or decode a compact glyph wire protocol even when given the full dictionary in its prompt. We expand the tokenizer by 5,125 single-token IDs (all Unicode 16 Egyptian hieroglyphs, layout controls, Private-Use grammar operators, and modern concept signs; 205,144 rows total) and train one Halo 1.3.0 SFT adapter (2× H200, 700 steps, EP2, live attention sinks, LoRA `r=32`, and full trainable `embed_tokens` and `lm_head`) across a 5,949-row compositional corpus with 49 active signs baked directly into the model weights. During blind handoff evaluation, the writer's raw integer token-ID array is spliced untouched into the reader's and replier's Harmony prompts without text re-encoding.

## Result

In a single paired 1× H200 evaluation (1,113s) across 12 disjoint held-out poems, ledgers, letters, and modern equipment rules × 3 seeds (36 trials per arm), the trained v0.3 adapter achieved **100% (36/36)** end-to-end exact blind raw-token handoffs versus **0% (0/36)** for stock `openai/gpt-oss-20b` prompted with the full 49-sign dictionary:

- Exact raw token-ID transport: 100% vs. 69.44% baseline
- Exact canonical writer packet: 100% vs. 2.78% baseline
- Exact blind reader gold recovery: 100% vs. 0% baseline
- Exact glyph reply: 100% vs. 0% baseline
- Writer wire tokens across 36 trials: 636 vs. 1,183 baseline (concise English = 672, full English = 873)
- Total pipeline tokens across 36 trials: 21,528 vs. 86,331 baseline
- Ordinary English regression probes: 100% vs. 100% baseline

## How to reproduce

See [competition/high-grug/prose/PROSE.md](high-grug/prose/PROSE.md). From the repository root in the public Halo 1.3.0 Hopper image (zero extra package installs):

```sh
# Fine-tuning (run.command / finetune.command, 2x H200, ~11 min)
python competition/high-grug/prose/halo_prose.py /tmp/hgs-prose-output --steps 700

# Judge single-model, single-seed eval (finetune.eval_command, 1x H200, ~2 min/seed):
# Swap --model between openai/gpt-oss-20b and toasterson/high-grug-gpt-oss-20b-v0.3 (or local checkpoint) and vary --seed.
python competition/high-grug/prose/evaluate_prose.py \
  --model toasterson/high-grug-gpt-oss-20b-v0.3 \
  --seed 42 --out /tmp/hgs-prose-eval-seed42.json

# Paired 3-seed reproduction (both arms in one job)
python competition/high-grug/prose/evaluate_prose.py \
  --adapter /tmp/hgs-prose-output/checkpoints/checkpoint-700 \
  --seeds 42 43 44 --out /tmp/hgs-prose-paired-eval.json
```

Evaluation runs via Transformers + PEFT in the Halo 1.3.0 image rather than a separate vLLM server because High Grug resizes untied `embed_tokens` and `lm_head` to 205,144 rows inside PEFT `modules_to_save`, requires live GPT-OSS attention sinks (`eager`), verifies active GPU weight rows against `adapter_model.safetensors`, and splices untouched raw integer token-ID arrays into `input_ids`. Measured paired outputs are recorded in `competition/high-grug/prose/artifacts/paired-eval-36-trials.json`.

## What it builds on

[OpenAI GPT-OSS 20B](https://huggingface.co/openai/gpt-oss-20b).

## Limits

All 5,125 signs occupy 1-to-1 token IDs in the tokenizer and matrix rows, while 49 signs are actively trained in this v0.3 grammar (and 67 in companion v0.4). Remaining reserved signs, full quantifiers/modalities, 2D quadrat layout (HG-Q), and arbitrary open-domain prose remain future work. General-capability checks cover 3 English math/knowledge probes (3/3 passed, 0 leaked glyphs) rather than a full instruction-following/tool-use suite.

## Acknowledgment

- Rules read and accepted by: @Toasterson, 2026-12-02
