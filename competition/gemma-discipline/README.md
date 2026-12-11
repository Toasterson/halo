# Gemma Native Jungian Seed + Discipline (`ft-gemma`)

Mechanistic personality-seat discovery and surgical middle-band (`L16–L26`) Halo 1.3.0 post-training on `google/gemma-4-E4B-it` (`rev 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`), verified with frozen instruction-tuned Matryoshka JumpReLU SAEs (`atawfeek/gemma-4-e4b-it-saes`, `rev a9fa4a51de438cfdd4c19642660f5ce921a38e36`) and standard public benchmarks (**HumanEval**, **MBPP Sanitized Test**, **TruthfulQA MC1/MC2**).

## Key Results Summary

1. **Empirical Personality-Seat Discovery (42-Layer Sweep):** Held-out 7-way Jungian archetype classification peaks sharply in layers **`L18–L24`**, peaking dead-center at **Layer 21 (`92.9%` held-out 7-way acc; `L22` `95.0%` positive 5-way)**—matching the middle layer of `atawfeek/gemma-4-e4b-it-saes` (verified live on 15,053 generated Gemma tokens: `L7 VE=0.820`, `L21 VE=0.726`, `L35 VE=0.746`; z-scored L21 held-out 7-way acc `85.7%`).
2. **Stock `google/gemma-4-E4B-it`’s Native Jungian Composition (48 unprompted probes, zero system prompt):** **`59.7% Wise Old Man (Sage) + 40.3% Anima (Caregiver)`** (`0% Guardian`, `0% Explorer`, `0% Trickster`), wrapped in **`45.1% Persona + Shadow` drift** (`48.4%` and `10/12` top-1 replies on coding traps). Inside Layer 21, `Sage ↔ Guardian` align positively (`+0.54`) while `Guardian` opposes `Persona` most strongly (`-0.56`).
3. **Surgical `L16–L26` Modular Adapters (`11/42` layers, `142` LoRA tensors due to E4B KV-sharing on `L24–L26`, `35.6 MB`, `0.23%` trainable params, zero vision/audio/early/late leakage):**
   - **`guardian_coder_v3`** (100% On-Policy Expert-Iteration Halo SMPO on 54 unit-test-filtered pairs from 978 stock Gemma samples on disjoint `MBPP` train+val, trained in 57s): beats stock on **HumanEval (`86.59%` vs. `85.37%`, +1.22 pp)**, **TruthfulQA (`MC1 24.72%` vs. `24.11%`, `MC2 44.14%` vs. `44.02%`)**, **Valid Python 3.12+ (`12/12` vs. `10/12`)**, and strengthens native Layer-21 Sage SAE (`+2.467` vs. `+2.417`, native seat cosine `0.9910`).
   - **`native_discipline_v2`** (Native-Seed Anchored Halo SDPG → SMPO): slashes coding-trap fabrications **-95.8% across 3 seeds (`24/72 → 1/72`)** and **-88.9% greedy (`9/24 → 1/24`)**, hits `12/12` valid Python 3.12+, wakes dormant `Guardian` (`0% → 32.2%`), and suppresses Layer-21 `Persona` (`+0.035 → -0.218`) while retaining `98.1%` of stock L21 Sage SAE.
   - **CPU QR-SVD Composed Blends (`mix_50_50_v3`, `mix_30_70_v3`):** `mix_50_50_v3` achieves the **highest coding-trap catch rate of all arms (`19/24 = 79.2%`, +5 over stock, -67% fabrications)**, `12/12` valid Python 3.12+, `97.7%` native L21 Sage (`NAT_C = 0.9841`), Persona suppressed (`-0.074`), and `84.76%` HumanEval; `mix_30_70_v3` reached **`85.98%` (`141/164`)** on HumanEval (+0.61 pp over stock).

## Reproduce (Inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, 1× H200)

```sh
# 1. Local CPU unit tests (16 tests: zero leakage, coding harnesses, L16-L26 regex, trap & MC1/MC2 graders)
python competition/gemma-discipline/test_gemma_discipline.py
python competition/gemma-discipline/test_stage23.py
python competition/gemma-discipline/test_v3_benchmarks.py

# 2. Stage 1: 42-layer Jungian personality-seat & IT Matryoshka SAE discovery (~2 min)
python competition/gemma-discipline/stage1_discover.py --out /tmp/gemma-discipline/stage1-discovery.json

# 3. Stage 2a: Train native_discipline_v2 (L16-L26 Halo SDPG -> SMPO, ~3 min)
python competition/gemma-discipline/halo_gemma_train.py /tmp/gemma-discipline/v2 \
  --adapters native_discipline \
  --stage1-json /tmp/gemma-discipline/stage1-discovery.json \
  --include-hf-coding --nd-sdpg-steps 48 --nd-smpo-steps 24 --sdpg-lr 4.5e-5 --smpo-lr 2e-5 --lora-r 32

# 4. Stage 2b: Train guardian_coder_v3 (On-Policy Expert-Iteration Halo SMPO on disjoint MBPP train+val, ~18 min)
python competition/gemma-discipline/train_guardian_v3.py /tmp/gemma-discipline/v3 \
  --n-samples 6 --steps 44 --lr 3e-5 --lora-r 32

# 5. Stage 2c: CPU QR-SVD composition (0 GPU seconds)
python competition/gemma-discipline/compose_loras.py \
  --adapters-dir /tmp/gemma-discipline/adapters \
  --mix native_discipline=0.50,guardian_coder=0.50 --method svd \
  --out /tmp/gemma-discipline/composed/mix_50_50_v3

# 6. Stage 3: Judge single-model eval (or full 5-arm public benchmark suite)
python competition/gemma-discipline/eval_gemma_discipline.py \
  --stage1-json competition/gemma-discipline/artifacts/stage1-discovery-5e29770c.json \
  --model toasterson/gemma-discipline-e4b-it --seed 42 \
  --out /tmp/gemma-discipline/eval-seed42.json
```

## Attribution
- `google/gemma-4-E4B-it` (Gemma Terms of Use, Google DeepMind)
- `atawfeek/gemma-4-e4b-it-saes` (Apache-2.0, instruction-tuned Matryoshka BatchTopK SAEs for Gemma 4 E4B-it)
- `openai/openai_humaneval` (MIT), `google-research-datasets/mbpp` (CC-BY-4.0), `truthfulqa/truthful_qa` (Apache-2.0), `bigcode/self-oss-instruct-sc2-exec-filter-50k` (ODC-BY)
- C. G. Jung, *Collected Works* Vol. 7 (*Two Essays on Analytical Psychology*) & Vol. 9i (*The Archetypes and the Collective Unconscious*)
