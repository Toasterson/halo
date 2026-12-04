# High Grug website workflow

One GPT-OSS-20B adapter serves the PM, coder, and reviewer. A role prompt selects each turn. Egyptian signs are dedicated token IDs, following the flat HG-S design in [Akh-Medu ADR 133](https://code.aopc.cloud/toasterson/akh-medu/src/commit/69f1205a09ed8eb1860b912404dbe752ef2d18f1/docs/ai/decisions/133-high-grug-canonical-spatial-language.md). The signs have modern governed meanings. Open-ended titles and HTML stay as text and count toward the token bill.

The training data uses authored requirement checklists in the model's analysis channel. The evaluation records analysis-channel length and native sign count, without storing generated analysis text. Those measurements show the form of the generated analysis; they do not identify the language of hidden activations. Plain HTML training examples are mixed in to preserve a non-glyph route. This profile targets static websites and does not teach arbitrary repository changes.

## Reproduce

Run from the repository root in the Halo 1.3.0 Hopper image. Training uses a single node with two H200 GPUs and writes to scratch:

```sh
python competition/high-grug/train_website.py /data/high-grug-website
python competition/high-grug/verify_website.py /data/high-grug-website/checkpoints/checkpoint-256
```

The launcher writes the exact Halo recipe and training rows under `/data/high-grug-website`. It uses stock Halo SFT with attention LoRA and saved input/output vocabulary modules. The latter are untied on GPT-OSS; both are trained so the new signs can be read and generated. This exports full vocabulary matrices beside the low-rank weights.

Run matched evaluation on the same cases and seeds `42`, `43`, and `44`. The no-adapter invocation runs the English and stock-tokenizer glyph controls; `--adapter` adds the trained condition. Export `training_provenance.json` with the tokenizer and adapter: it records the attention-sink policy needed to serve the trained checkpoint. The base controls use the stock model policy.

```sh
python competition/high-grug/website_eval.py \
  --adapter /data/high-grug-website/checkpoints/checkpoint-256 \
  --out /data/high-grug-website/results.json
python competition/high-grug/website_chat.py \
  /data/high-grug-website/results.json /data/high-grug-website/demo.html
```

Four held-out site titles and feature combinations do not occur in the training set. The Night Market Field Guide is the fixed demo; the chat exposes the actual model outputs, the HTML it received, and independent acceptance checks. The evaluator forwards each actual response, including errors. It measures completed workflows, working sites, correct review verdicts and model tokens at every stage. The static tests cover declared document features; they do not prove accessibility, layout quality, or general web-development ability.
