# Submission

<!-- One page at most. Kept in step with competition/submission.yaml. -->

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Best-use tracks: none
- Team lead: @Toasterson
- Branch of the public fork that holds the final code: `archetypes-glimmer`

## What changed and why

Prompting a base model to adopt Jungian communicative voices often drifts across turns or degrades when facts change, while runtime residual-stream steering requires custom inference hooks outside stock vLLM. Building on Robin Kroonen’s Apache-2.0 Glimmer Scope finding that clean character steering in `Muse-Glimmer-30B` peaks at layers 21–27 (Layer 24 best), we target Halo 1.3.0 LoRA strictly to the middle band (`layers 18–33` of 52, keeping early representation layers `0–17`, late knowledge/math/tool layers `34–51`, and the vision tower frozen) on a paired-fact Akh-Medu ADR 044 corpus covering four canonical archetypes (`sage`, `guardian`, `healer`, `explorer`) plus `neutral` and general-capability retention rows. Frozen Layer-24 TopK SAE probes (`kroonen-ai/glimmer-scope-saes`) measure mechanistic target-vs-offtarget activation lift alongside behavioral evidence-update and general-capability checks.

## Result

Pending first 1× H200 GPU run (`result.baseline` and `result.value` intentionally left empty in `competition/submission.yaml` until measured). CPU corpus disjointness, middle-band LoRA regex (16 layers × 7 projections = 112 modules), and judge CLI tests pass locally.

## How to reproduce

```bash
python competition/archetypes-glimmer/halo_archetypes.py /tmp/glimmer-archetypes --band middle --steps 120
```

Single-model, single-seed evaluation (`finetune.eval_command`, swap `--model` between `meta-models/Muse-Glimmer-30B` and the trained adapter and vary `--seed`):

```bash
python competition/archetypes-glimmer/eval_archetypes.py \
  --model /tmp/glimmer-archetypes/checkpoints/checkpoint-120 \
  --seed 42 --out /tmp/glimmer-archetypes/eval-seed42.json
```

Target hardware: 1× H200 (runtime to be measured on first GPU run).

## What it builds on

- [Meta Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B)
- [Glimmer Scope](https://github.com/kroonen-ai/glimmer-scope) (Apache-2.0, Robin Kroonen / Kroonen AI Inc.)
- [Glimmer Scope SAEs](https://huggingface.co/kroonen-ai/glimmer-scope-saes) (Apache-2.0)

## Limits

No GPU measurements are recorded yet; this commit establishes the CPU-verified corpus, Halo `ft-meta` middle-band LoRA recipe, Layer-24 SAE probe, and judge evaluation CLI ahead of the bounded GPU pilot.

## Acknowledgment

- Rules read and accepted by: @Toasterson, 2026-12-02 (GitHub App confirmed installed on 2026-12-08)
