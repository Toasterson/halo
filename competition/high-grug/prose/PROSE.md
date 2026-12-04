# High Grug prose & poetry (v0.3)

One GPT-OSS-20B adapter trained with Halo 1.3.0 handles bidirectional translation (`encode`, `read`, `reply`) across poems, ledgers, letters, and modern equipment rules using 1-to-1 single-token Egyptian hieroglyphs and grammar controls.

## Vocabulary & Architecture

- **1-to-1 tokenizer expansion (`glyphs.json`):** 5,125 new single-token IDs (`200019–205143`) covering all 5,067 Unicode 16 Egyptian hieroglyphs, 38 format/editorial controls, 18 Private-Use grammar controls, and 2 Private-Use modern concepts (`battery`, `emergency-light`). Both untied matrices (`embed_tokens` and `lm_head`) expand from 201,088 to **205,144 rows** (+4,056 physical rows) and are trained in full alongside attention LoRA (`r=32`, `alpha=64`) with **live GPT-OSS attention sinks** (`reset_sinks: false`).
- **Active lexicon (49 signs):** 23 concepts (21 Unicode 16 hieroglyphs + 2 modern PUA) and 26 forms/operators (8 hieroglyph predicates + 18 PUA controls) baked directly into adapter weights—eliminating per-turn dictionary prompts.
- **Exact raw token-ID handoff:** During evaluation, the writer's raw integer ID array between `<|channel|>final<|message|>` and `<|return|>` is spliced directly into the blind reader's and replier's Harmony prompts without text re-encoding and asserted element-for-element equal.

## Reproduce

Run from the repository root inside the public Halo 1.3.0 Hopper image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`).

### 1. CPU unit tests (codec, 5,125 inventory parity, disjointness)

```sh
python competition/high-grug/prose/test_prose.py
```

### 2. Train on 2× H200 (700 steps, EP2, live sinks)

```sh
python competition/high-grug/prose/halo_prose.py /tmp/hgs-prose-output --steps 700
python competition/high-grug/prose/halo_prose.py /tmp/hgs-prose-output/checkpoints/checkpoint-700 --verify
```

### 3. Paired base vs. adapter blind handoff evaluation (1× H200, 36 trials × arm, seeds 42–44)

```sh
python competition/high-grug/prose/evaluate_prose.py \
  --adapter /tmp/hgs-prose-output/checkpoints/checkpoint-700 \
  --out /tmp/hgs-prose-paired-eval.json
```

Omitting `--adapter` evaluates the stock `openai/gpt-oss-20b` baseline (given the full v0.3 dictionary in its system prompt). Passing `--adapter` evaluates both the stock baseline and the trained adapter in the same job across all 12 disjoint held-out texts (6 original + 6 novel) × 3 seeds (36 trials per arm) plus 3 ordinary English regression probes.

## Scope & Limitations

- All 5,125 signs occupy single token IDs in the tokenizer and matrix rows, while **49 signs** are actively trained in this v0.3 grammar. The remaining reserved Unicode signs, full quantifiers/modalities, and 2D quadrat layout (HG-Q) are future work.
- Open-vocabulary unseen literals (names, numbers, plural units) are preserved via bounded literal sections and pay their ordinary BPE token cost, so strict numeric/unit ledgers can take more wire tokens than concise English while still beating full prose English.
