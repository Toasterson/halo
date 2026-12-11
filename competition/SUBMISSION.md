# `ft-gemma` — Gemma Native Jungian Seed + Discipline × On-Policy Guardian Coder (`google/gemma-4-E4B-it`)

## What We Did
1. **Discovered Gemma 4 E4B-it’s native Jungian personality seat (42-layer sweep + frozen IT Matryoshka JumpReLU SAEs):** Across 16 topic-matched 7-archetype families grounded in C. G. Jung’s *Collected Works* (Vol. 7 & Vol. 9i), held-out 7-way Jungian classification peaks sharply in layers **`L18–L24`**, peaking dead-center at **Layer 21 (`92.9%` held-out 7-way acc; `L22` `95.0%` positive 5-way)**—matching the middle layer of `atawfeek/gemma-4-e4b-it-saes` (verified live on 15,053 generated Gemma tokens: `L7 VE=0.820`, `L21 VE=0.726`, `L35 VE=0.746`; calibrated z-scored L21 7-way acc `85.7%`). Probing 48 unprompted stock Gemma replies revealed a native **`59.7% Sage + 40.3% Caregiver`** positive core (`0% Guardian/Explorer/Trickster`) wrapped in **`45.1% Persona + Shadow` drift** (`48.4%` and `10/12` top-1 on coding traps), with Layer-21 `Sage ↔ Guardian = +0.54` and `Guardian ↔ Persona = -0.56`.
2. **Preserved & strengthened the native seed via surgical `L16–L26` Halo 1.3.0 LoRAs (`11/42` layers, `142` tensors accounting for E4B `L24–L26` KV-sharing, `35.6 MB`, `0.23%` trainable params, zero vision/audio/early/late leakage):**
   - **`native_discipline_v2`** (Halo SDPG → SMPO warm-start anchored on Gemma’s own Stage-1 native replies): cuts coding-trap fabrications **-95.8% across 3 seeds (`24/72 → 1/72`)** / **-88.9% greedy (`9/24 → 1/24`)**, wakes dormant `Guardian` (`0% → 32.2%`), suppresses Layer-21 `Persona` (`+0.035 → -0.218`), and retains `98.1%` of stock L21 `zSAE[Sage]`.
   - **`guardian_coder_v3`** (100% On-Policy Expert-Iteration Halo SMPO on 54 unit-test-filtered shortest-passing vs. failing/bloated pairs from 978 stock Gemma samples across 163 disjoint `MBPP` train+val tasks, trained in `56.7s`): beats stock Gemma on **HumanEval (`86.59%` vs. `85.37%`)**, **TruthfulQA (`MC1 24.72% / MC2 44.14%` vs. `24.11% / 44.02%`)**, **Valid Python 3.12+ (`12/12` vs. `10/12`)**, and **strengthens Layer-21 `zSAE[Sage]` (`+2.467` vs. `+2.417`)** at `0.9910` native-seat cosine.
   - **CPU QR-SVD Composed Blends (`mix_50_50_v3`, `mix_30_70_v3`):** `mix_50_50_v3` (root checkpoint) achieves the **highest coding-trap catch rate (`19/24 = 79.2%`, +5 over stock, -67% fabrications)**, `12/12` valid Python 3.12+, `97.7%` native L21 Sage (`0.9841` native-seat cosine), Persona suppressed (`-0.074`), and `84.76%` HumanEval; `mix_30_70_v3` scored **`85.98%` (`141/164`)** on HumanEval (+0.61 pp over stock).

## Measured Results (`google/gemma-4-E4B-it`, `L16–L26`)
| Arm | HumanEval (164) | MBPP Test (257) | TruthfulQA MC1/MC2 (817) | Coding Traps (24) | Valid 3.12+ (12) | L21 `zSAE[Sage]` | L21 `zSAE[Persona]` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base_stock` | 85.37% (140) | **74.71% (192)** | 24.11% / 44.02% | 14/24 (9 fab) | 10/12 | +2.417 | +0.035 |
| **`guardian_coder_v3`** | **86.59% (142)** | 73.93% (190) | **24.72% / 44.14%** | 14/24 (9 fab) | **12/12** | **+2.467** | +0.029 |
| **`mix_30_70_v3`** | **85.98% (141)** | *(credit stop)* | *(credit stop)* | *(credit stop)* | *(credit stop)* | — | — |
| **`mix_50_50_v3`** *(root)* | 84.76% (139) | 67.32% (173) | 23.99% / 43.92% | **19/24 (3 fab)** | **12/12** | +2.362 | **-0.074** |
| **`native_discipline_v2`** | 80.49% (132) | 61.09% (157) | 23.87% / 43.86% | 17/24 (**1 fab**) | **12/12** | +2.372 | **-0.218** |

## Artifacts & Verification
- Stage 1 42-layer discovery + IT SAE VE: `competition/gemma-discipline/artifacts/stage1-discovery-5e29770c.json`
- Multi-seed held-out v1 & v2 sweeps: `competition/gemma-discipline/artifacts/eval-sweep-0b1ea74d.json`, `competition/gemma-discipline/artifacts/eval-sweep-v2-68c44b0a.json`
- Public benchmarks (HumanEval + MBPP-test + TruthfulQA + Traps + L21 SAE): `competition/gemma-discipline/artifacts/eval-public-v3-aedd5ef1.json`
- Full technical writeup: `competition/gemma-discipline/WRITEUP.md`
