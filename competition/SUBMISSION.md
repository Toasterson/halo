# Submission

<!-- One page at most. Kept in step with competition/submission.yaml. -->

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Best-use tracks: none
- Team lead: @Toasterson
- Branch of the public fork that holds the final code: `archetypes-glimmer`
- Public checkpoint: [toasterson/glimmer-archetypes-muse-30b](https://huggingface.co/toasterson/glimmer-archetypes-muse-30b)
- Public dataset: [toasterson/glimmer-archetypes-corpus](https://huggingface.co/datasets/toasterson/glimmer-archetypes-corpus)
- Public writeup: [toasterson/glimmer-archetypes-halo-writeup](https://huggingface.co/spaces/toasterson/glimmer-archetypes-halo-writeup)
- Public X post: [x.com/TheRealToaster/status/2131116821784760825](https://x.com/TheRealToaster/status/2131116821784760825)

## What changed and why

Prompting a base model to adopt distinct Jungian communicative voices often collapses into shared generic boilerplate or leaks meta-roleplay language, while runtime residual-stream steering requires custom inference hooks outside stock vLLM and can degrade fluency. Building on Robin Kroonen’s Apache-2.0 Glimmer Scope finding that clean character steering in `Muse-Glimmer-30B` peaks sharply at layers 21–27 (Layer 24 best), we target Halo 1.3.0 LoRA strictly to the **middle band (`layers 18–33` of 52; 16 layers / 224 tensors = 31% of full LoRA params)**—keeping early layers `0–17`, late knowledge/math/tool layers `34–51`, `self_attn.gate_proj`, and the vision tower completely frozen. Training uses a deterministic 320-row Akh-Medu ADR 044 paired-fact corpus covering four canonical archetypes (`sage`, `guardian`, `healer`, `explorer`) plus `neutral` and general-capability retention rows (`120` steps, `468s` on 1× H200, loss `2.9301 → 0.02926`).

## Result

### 1. Pilot 3-way & Full-Band (`L0–L51`) Ablation (480 replies + 8 general probes/arm, 3 seeds)
Measured on 1× H200 (`batch_size=16`, seeds `42–44`, `temperature=0.3`, `top_p=0.9`) across 16 strictly disjoint held-out paired-fact families plus 8 untagged general-capability probes, scored with frozen `kroonen-ai/glimmer-scope-saes` Layer-24 probes:

- **Layer-24 CAA archetype selectivity:** **94.53%** (`L18–L33`, `113 MB`) vs. **67.19%** prompted base (**+27.34 pp**; runtime L24 steering `0.35`: **55.73%**; full-band `L0–L51`, `366 MB`: **98.18%**)
- **Layer-24 SAE top-32 / unique selectivity:** **61.46% / 60.42%** (`L18–L33`) vs. **41.15% / 53.91%** base (full-band `L0–L51`: **59.90% / 63.54%**)
- **Layer-24 SAE target lift vs. neutral:** **+0.58881** (`L18–L33`, **6.2×** base `+0.09492`; full-band: `+0.58550`)
- **Neutral general-probe L24 SAE bleed (lower = cleaner):** **0.4919** (`L18–L33`, cleanest) vs. **0.5673** base and **0.5582** full-band (`+13.5%` more bleed)
- **Meta-roleplay leaks / General probes:** **0 / 8 of 8 (100%)** on both LoRA arms vs. **15 / 7 of 8 (87.5%)** base
- **Substring evidence-update heuristic:** **92.19%** (`L18–L33`) vs. **89.58%** (`L0–L51`, `-2.61 pp`) and **98.96%** base

### 2. Modular Composable 5-Archetype Suite (v2: Halo SDPG → SMPO + CPU LoRA Composer)
Trained five independent, hot-swappable `L18–L33` LoRAs (`sage`, `guardian`, `healer`, `explorer`, **`heyoka`** — `112.5 MB` each) using Layer-24 Persona-Vector confidence-weighted Halo SDPG (`self_distill.py`) followed by Halo SMPO (`smpo.py`), then composed arbitrary percentage mixes on CPU in `<1s` via skinny-QR SVD fusion (`compose_voices.py`):

- **Zero meta-roleplay leaks (`0`) across all 1,056 generated replies** (all 5 pure voices + 5 composed blends)
- **Evidence-update accuracy jumped to 95.8%–100.0%** on Sage (`100%`), Explorer (`100%`), Heyoka (`95.8%`), `Heyoka 50/50 Healer` (`100%`), `Heyoka 85/15 Healer` (`97.9%`), `Sage 70/30 Explorer` (`100%`), and `Heyoka 60/40 Guardian` (`100%`)
- **Strictly monotonic continuous percentage control (`Heyoka ↔ Healer` blend sweep, 3 seeds):**
  - Requested Heyoka %: `0% → 15% → 50% → 85% → 100%`
  - Realized Layer-24 unique SAE Heyoka share: **`12.6% → 21.3% → 70.2% → 88.6% → 91.2%`** (`85/15` mix lands at **`88.6% Heyoka / 11.4% Healer`** with `97.9%` evidence accuracy and `0` leaks)
  - Realized Layer-24 CAA Heyoka share: **`39.3% → 43.8% → 62.2% → 67.6% → 68.7%`**

## How to reproduce

From the repository root inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (1× H200, ~8 min training, ~1.6 min/seed eval):

```bash
python competition/archetypes-glimmer/halo_archetypes.py /tmp/glimmer-archetypes --band middle --steps 120
python competition/archetypes-glimmer/eval_archetypes.py \
  --model toasterson/glimmer-archetypes-muse-30b \
  --sae-directions competition/archetypes-glimmer/artifacts/l24-directions.json --with-sae \
  --seed 42 --out /tmp/glimmer-archetypes/eval-seed42.json
```

Artifacts: `competition/archetypes-glimmer/artifacts/l24-directions.json`, `eval-3way-480-trials.json`, `eval-full120-ablation.json`, `l24-directions-5arch.json`, and `eval-modular-v2-svd.json`.

To compose any custom voice mix on CPU (zero GPU required):

```bash
python competition/archetypes-glimmer/compose_voices.py \
  --adapters-dir /tmp/modular-v2 --mix heyoka=0.85,healer=0.15 --method svd --out /tmp/heyoka85-healer15
```

## What it builds on

- [Meta Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B)
- [Glimmer Scope](https://github.com/kroonen-ai/glimmer-scope) (Apache-2.0, Robin Kroonen / Kroonen AI Inc.)
- [Glimmer Scope SAEs](https://huggingface.co/kroonen-ai/glimmer-scope-saes) (Apache-2.0)

## Limits

Evaluation uses 16 disjoint held-out paired-fact families and 8 general-capability probes; broader general benchmarks (MMLU/GSM8K) remain future work. In v2 modular evaluation without prompt tags, concise modular replies (`27–38` tok vs. `143` tok verbose neutral base) make Guardian’s unique L24 SAE delta negative relative to neutral base, and several single-voice adapters inherit base’s `gen-inst-1` (`'2,4,6'`) miss (`7/8`).

## Acknowledgment

- Rules read and accepted by: @Toasterson, 2026-12-02 (GitHub App confirmed installed on 2026-12-08)
