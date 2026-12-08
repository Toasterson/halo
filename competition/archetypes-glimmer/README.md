# Glimmer Archetypes (`ft-meta`) — Akh-Medu ADR 044 × Glimmer Scope Layer-24 SAE Post-Training

Post-train `meta-models/Muse-Glimmer-30B` (`rev 1297fd7dfeac4598948a5d15886968435c81c2b7`) with Halo 1.3.0 to switch cleanly across four canonical Akh-Medu Jungian communicative archetypes (**Sage**, **Guardian**, **Healer**, **Explorer**) plus plain **Neutral** without degrading general capabilities or losing evidence fidelity when facts change.

## Core Hypothesis (Informed by Glimmer Scope)

Robin Kroonen’s Apache-2.0 [Glimmer Scope](https://github.com/kroonen-ai/glimmer-scope) (`kroonen-ai/glimmer-scope-saes`, `rev a3fd6c9`) demonstrated across 170,000+ steering tests on `Muse-Glimmer-30B` that clean steering and character archetypes peak sharply at **40–55% depth (layers 21–27 of 52; Layer 24 best)**.

We turn that mechanistic finding into a surgical post-training and evaluation pipeline:

1. **Middle-band Halo LoRA (`L18–L33`, 16/52 layers = 31% of full LoRA params):** Focuses adaptation around the Layer 21–27 persona steering band while keeping layers `0–17` and `34–51` (plus vision tower and projector) completely frozen to protect general math, knowledge, instruction-following, and tool-use capabilities.
2. **ADR 044 Paired-Fact Separation:** Every training and held-out scenario has an `original_fact` and a `changed_fact` (16 training families / 32 situations; 16 strictly disjoint held-out families / 32 situations), testing that the model updates its factual conclusion while holding its archetype voice constant.
3. **Frozen Layer-24 SAE Mechanistic Probing:** `sae_probe.py` extracts Jungian archetype directions from `kroonen-ai/glimmer-scope-saes` (`layer-24`, 65,536 TopK latents), and `eval_archetypes.py` measures exact L24 SAE target-vs-offtarget lift alongside behavioral evidence-update and general-capability probes—comparing prompted stock Glimmer, runtime L24 steering, and Halo middle-band LoRA.

## Reproduce (Inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, 1× H200)

```sh
# 1. CPU unit tests (disjointness, middle-band LoRA regex, CLI & graders)
python competition/archetypes-glimmer/test_archetypes.py

# 2. Extract frozen Layer-24 SAE archetype directions on stock Muse-Glimmer-30B (~4 min)
python competition/archetypes-glimmer/sae_probe.py --out /tmp/glimmer-archetypes/l24-directions.json

# 3. Train middle-band (L18-L33) Halo LoRA on 1x H200 (~8 min, 120 steps)
python competition/archetypes-glimmer/halo_archetypes.py /tmp/glimmer-archetypes --band middle --steps 120

# 4. Judge single-model, single-seed eval (--model accepts base, local checkpoint, or HF Hub ID)
python competition/archetypes-glimmer/eval_archetypes.py \
  --model /tmp/glimmer-archetypes/checkpoints/checkpoint-120 \
  --sae-directions /tmp/glimmer-archetypes/l24-directions.json --with-sae \
  --seed 42 --out /tmp/glimmer-archetypes/eval-seed42.json
```

## Attribution

Builds on:
- `meta-models/Muse-Glimmer-30B` (Apache-2.0)
- `kroonen-ai/glimmer-scope` and `kroonen-ai/glimmer-scope-saes` (Apache-2.0, Robin Kroonen / Kroonen AI Inc.)
- Akh-Medu ADR 044 (Communicative Intelligence) and Jungian psyche framework
