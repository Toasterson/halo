# Submission

<!-- One page at most. Kept in step with competition/submission.yaml. -->

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Best-use tracks: none
- Team lead: @Toasterson
- Branch of the public fork that holds the final code: `archetypes-glimmer`

## What changed and why

Prompting a base model to adopt distinct Jungian communicative voices often collapses into shared generic boilerplate or leaks meta-roleplay language, while runtime residual-stream steering requires custom inference hooks outside stock vLLM and can degrade fluency. Building on Robin Kroonen’s Apache-2.0 Glimmer Scope finding that clean character steering in `Muse-Glimmer-30B` peaks sharply at layers 21–27 (Layer 24 best), we target Halo 1.3.0 LoRA strictly to the **middle band (`layers 18–33` of 52; 16 layers / 224 tensors = 31% of full LoRA params)**—keeping early layers `0–17`, late knowledge/math/tool layers `34–51`, `self_attn.gate_proj`, and the vision tower completely frozen. Training uses a deterministic 320-row Akh-Medu ADR 044 paired-fact corpus covering four canonical archetypes (`sage`, `guardian`, `healer`, `explorer`) plus `neutral` and general-capability retention rows (`120` steps, `468s` on 1× H200, loss `2.9301 → 0.02926`).

## Result

Measured on 1× H200 (`batch_size=16`, seeds `42–44`, `temperature=0.3`, `top_p=0.9`) across 16 strictly disjoint held-out paired-fact families (32 situations × 5 voices × 3 seeds = 480 replies/arm, 384 archetype trials/arm) plus 8 untagged general-capability probes, scored with frozen `kroonen-ai/glimmer-scope-saes` Layer-24 probes:

- **Layer-24 CAA archetype selectivity:** **94.53%** vs. **67.19%** prompted base (**+27.34 pp**; runtime L24 steering `0.35`: **55.73%**)
- **Layer-24 SAE top-32 archetype selectivity:** **61.46%** vs. **41.15%** base (runtime steering: **51.82%**)
- **Layer-24 SAE unique-latent selectivity:** **60.42%** vs. **53.91%** base (runtime steering: **55.47%**)
- **Layer-24 SAE target lift vs. neutral:** **+0.58881** vs. **+0.09492** base (**6.2×**; runtime steering: **+0.16990**)
- **Meta-roleplay leaks across 480 replies:** **0** vs. **15** base (runtime steering: **7**)
- **General-capability probes (8 untagged math/knowledge/instruction/tool-JSON checks):** **100.0% (8/8)** vs. **87.5% (7/8)** base (runtime steering: **87.5%**)
- **Mean archetype reply length:** **37.9 tokens** vs. **131.0 tokens** base
- **Substring evidence-update pair heuristic:** **92.19%** vs. **98.96%** base (concise paraphrases occasionally omitted literal substring cues)
- **Auxiliary lexical cue top-1:** **71.09%** vs. **82.03%** base (runtime steering: **39.58%**)

## How to reproduce

From the repository root inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (1× H200, ~8 min training, ~1.6 min/seed eval):

```bash
python competition/archetypes-glimmer/halo_archetypes.py /tmp/glimmer-archetypes --band middle --steps 120
python competition/archetypes-glimmer/eval_archetypes.py \
  --model /tmp/glimmer-archetypes/checkpoints/checkpoint-120 \
  --sae-directions competition/archetypes-glimmer/artifacts/l24-directions.json --with-sae \
  --seed 42 --out /tmp/glimmer-archetypes/eval-seed42.json
```

Artifacts: `competition/archetypes-glimmer/artifacts/l24-directions.json` and `competition/archetypes-glimmer/artifacts/eval-3way-480-trials.json`.

## What it builds on

- [Meta Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B)
- [Glimmer Scope](https://github.com/kroonen-ai/glimmer-scope) (Apache-2.0, Robin Kroonen / Kroonen AI Inc.)
- [Glimmer Scope SAEs](https://huggingface.co/kroonen-ai/glimmer-scope-saes) (Apache-2.0)

## Limits

Current pilot uses 16 training families (320 rows), 16 disjoint held-out families, and 8 general-capability probes; full-depth L0–L51 LoRA ablation and broader general-capability suites remain open. Public Hugging Face checkpoint/dataset publication, public writeup, X post, and public fork submission (`final_review: true`) remain gated on final approval.

## Acknowledgment

- Rules read and accepted by: @Toasterson, 2026-12-02 (GitHub App confirmed installed on 2026-12-08)
