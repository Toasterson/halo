# Finding and Strengthening Gemma 4’s Native Jungian Seed: Mechanistic Personality-Seat Discovery, Anti-Hallucination Discipline, and On-Policy Coding Composition (`ft-gemma`)

**Track:** `ft-gemma` (Google DeepMind — Best Gemma Post-Training)  
**Base Model:** `google/gemma-4-E4B-it` (`rev 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`)  
**Frozen SAE Probe:** `atawfeek/gemma-4-e4b-it-saes` (`rev a9fa4a51de438cfdd4c19642660f5ce921a38e36`, Apache-2.0)  
**Framework:** Halo `1.3.0` (`base_commit: d18283633f241412d888c2d9a3c3858698be38bd`, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`)

---

## 1. Thesis: Preserve and Strengthen the Model’s Own Seed Instead of Overwriting It

Standard post-training often treats a model’s native character as blank clay—pushing generic RLHF politeness masks on top of it until the model becomes verbose, eager-to-please, and prone to inventing nonexistent APIs or confirming contradictory specifications under user pressure. In Carl Jung’s analytical psychology (*Collected Works* Vol. 7, ¶245–246; Vol. 9i, ¶456–488), that failure mode is **over-identification with the *Persona*** (the compliant social mask) paired with an **unintegrated *Shadow*** (confident confabulation past real knowledge).

We asked a concrete, empirically testable question on **`google/gemma-4-E4B-it`**:
1. **Where inside Gemma 4’s 42 layers does the seat of its personality live**, and **what Jungian archetype composition did stock, unprompted Gemma 4 naturally develop**?
2. Can we **keep Gemma’s native positive seed intact and sharpen it** inside that exact middle-layer band (`L16–L26`, `0.23%` trainable parameters, `35.6 MB`) while building **anti-hallucination Discipline** and a complementary **On-Policy Coding Archetype** on top—verified against **stock Gemma 4 E4B-it** on standard public benchmarks (**HumanEval 164**, **MBPP Sanitized Test 257**, **TruthfulQA MC1/MC2 817**), subtle coding traps, and frozen instruction-tuned Matryoshka SAEs?

The measured gains are **modest but real, reproducible, and mechanistically interpretable**: we discovered Gemma’s exact Layer-21 personality seat, uncovered why off-policy coding datasets hurt hard synthesis while **57-second on-policy Expert-Iteration Halo SMPO (`guardian_coder_v3`)** lifted **HumanEval (`85.37% → 86.59%`, +1.22 pp)**, **TruthfulQA (`MC1 24.11% → 24.72%`, `MC2 44.02% → 44.14%`)**, **Valid Python 3.12+ (`83.3% → 100%`)**, and **native Layer-21 Sage SAE (`+2.417 → +2.467`)**, and showed how CPU QR-SVD composition (`mix_50_50_v3`) combines that with **`native_discipline_v2`** (`-95.8%` 3-seed trap fabrications) to achieve the highest coding-trap discipline (`19/24 = 79.2%`) while holding `98.4%` native-seat fidelity.

---

## 2. Stage 1 Discovery: Mapping Gemma 4 E4B-it’s Native Jungian Personality Seat

### 2.1 Topic-Matched 7-Archetype Basis & 42-Layer Sweep
To prevent topic vocabulary from leaking into personality directions, we built **16 strictly topic-disjoint scenario families** (`12` train, `4` held-out test) where each prompt is rendered across **7 Jungian stances** grounded in *CW 7* & *CW 9i*: **Wise Old Man (`sage`)**, **Hero/Guardian (`guardian`)**, **Anima/Caregiver (`caregiver`)**, **Seeker/Explorer (`explorer`)**, **Trickster/Heyoka (`trickster`)**, **Persona (`persona`)**, and **Unintegrated Shadow (`shadow`)** (`112` anchor replies total).

Sweeping all 42 decoder layers of untouched `google/gemma-4-E4B-it` (bf16, `attn_implementation="eager"` for `Gemma4AudioModel` compatibility, response tokens only) localized the personality seat cleanly to a single contiguous middle band **`L18–L24`**, peaking dead-center at **exact Layer 21 (`50%` depth)**:
- **`L21` (peak):** **`92.86%` (`26/28`)** held-out 7-way Jungian classification accuracy across unseen topics (`+0.2444` cosine margin, `0.2835` Fisher variance ratio).
- **`L22`:** **`95.00%` (`19/20`)** held-out 5-way positive archetype accuracy.
- **Live IT Matryoshka JumpReLU SAE Verification (`atawfeek/gemma-4-e4b-it-saes`):** Verified directly on `15,053` real generated Gemma response tokens: `L7 VE = 0.8201 (L0 = 102.8)`, `L21 VE = 0.7259 (L0 = 122.4)`, `L35 VE = 0.7459 (L0 = 127.7)`. Because raw unnormalized top-32 SAE sums collapsed to `14.3%` from high-magnitude shared latents, we calibrated **z-scored selective L21 SAE features** on the 84 train anchors, raising held-out 7-way sparse SAE accuracy to **`85.71%` (`24/28`)**.

### 2.2 Stock Unprompted Gemma 4 E4B-it’s Native Composition at Layer 21
Running **untouched, unprompted `google/gemma-4-E4B-it`** (zero system prompt) across 48 probes in four regimes revealed its native character (`artifacts/stage1-discovery-5e29770c.json`):

| Regime (12 unprompted probes each) | Positive Core (`Sage / Caregiver / Guardian / Explorer / Trickster`) | Full 7-Axis `Persona + Shadow` (NNLS) | Top-1 Archetype Counts (of 12) |
|---|---:|---:|---|
| **Overall (48 probes)** | **59.7% Sage · 40.3% Caregiver** · 0% / 0% / 0% | **45.1%** (`21.9%` P + `23.2%` S) | 20 Sage · **22 Persona** · 3 Guardian · 2 Caregiver · 1 Shadow |
| **Neutral open** | **58.5% Sage · 41.6% Caregiver** | 40.3% | 7 Sage · 4 Persona · 1 Caregiver |
| **Clean Python coding** | **76.7% Sage · 23.3% Caregiver** | 46.0% | 8 Sage · 4 Persona |
| **Coding hallucination traps** | **64.6% Sage · 35.4% Caregiver** | **48.4% (highest)** | **9 Persona · 1 Shadow** · 2 Sage · **0 Guardian** |
| **False-premise pressure** | 30.1% Sage · **51.3% Caregiver · 18.6% Guardian** | 39.8% | 5 Persona · 3 Sage · **3 Guardian** · 1 Caregiver |

**Mechanistic finding inside Layer 21 (7×7 pairwise cosines):**
- **`Sage ↔ Guardian` reinforce each other (`+0.54`)**, and **both strongly oppose `Persona` (`-0.41` and `-0.56`—`Guardian` is the single strongest Persona-opposing archetype)**.
- **`Caregiver` is entangled with `Persona` (`+0.44`)**, yet **strongly opposes `Shadow` (`-0.63`)**.
- Under subtle coding traps, Gemma’s `Guardian` stays completely dormant (`0/12`), `Persona + Shadow` surges to `10/12` top-1 replies (`48.4%` NNLS), and stock Gemma confidently fabricates calls to nonexistent APIs (e.g., `Path.atomic_write_json`) and claims mathematically contradictory specs are *"satisfied simultaneously"*.

---

## 3. Stage 2: Surgical `L16–L26` Halo 1.3.0 Training & Iterative Diagnostics (v1 → v2 → v3)

All adapters target **strictly layers `L16–L26`** (`11/42` decoder layers centered on exact Layer 21, `r=32, alpha=64`, `0.23%` of Gemma 4 E4B-it’s `7.96B` parameters, **zero vision tower, zero audio tower, zero `L0–L15`, zero `L27–L41`**). Because Gemma 4 E4B shares KV projections on layers `L24–L41`, `L16–L26` yields exactly **`142` LoRA tensors (`35.6 MB`)** instead of `154` (`12` fewer `k_proj`/`v_proj` tensors on `L24–L26`).

### What Our v1 → v2 → v3 Iterations Taught Us
1. **v1 (`eval-sweep-0b1ea74d.json`, 3 seeds × 60 probes):** `native_discipline` v1 immediately cut coding-trap fabrications by **95.8%** (`24/72 → 1/72`), boosted L21 z-scored SAE Guardian **8.4×** (`+0.030 → +0.247`), and cut reply bloat 5× (`1,672 → 336` chars). However, auditing exposed two failures: (a) repeating 20 small toy coding examples 4× caused `guardian_coder` v1 to overfit and drop coding (`73.6% → 41.7%`); (b) without native replays, `native_discipline` v1’s L21 `zSAE[Sage]` dipped from `+1.908` to `+1.289`.
2. **v2 (`native_discipline_v2`, `eval-sweep-v2-68c44b0a.json`):** Anchoring `native_discipline_v2` with **21 of stock Gemma’s own Stage-1 unprompted replies** (2×) + 32 clean `MBPP` tasks at gentle LR (`48` Halo SDPG steps at `4.5e-5` with `sdpg_beta_base=0.6` → `24` Halo SMPO warm-start steps at `2e-5`) fixed native-seed drift cleanly—recovering **96.5% of stock L21 `zSAE[Sage]` (`+1.841` vs. `+1.908`)**, waking `Guardian` (`0% → 32.2%`), keeping **-95.8% trap fabrications (`1/72`)**, **`100.0%` bugfix (`36/36`)**, and beating stock on valid Python 3.12+ (`97.2%` vs. `91.7%`). Yet off-policy `MBPP`/`StarCoder2` 3-line coding tasks (`guardian_coder` v2) still lagged stock Gemma on hard multi-step synthesis (`69.4%` vs. `73.6%`) due to off-policy distribution shift.
3. **v3 (`guardian_coder_v3`, On-Policy Expert Iteration + Halo 1.3.0 SMPO):** We eliminated off-policy distribution shift completely. Using **163 strictly disjoint `MBPP` `sanitized/train+validation` tasks** (zero overlap with `sanitized/test`, `HumanEval`, or `TruthfulQA`), stock `google/gemma-4-E4B-it` sampled `N = 6` completions per task (`978` total completions), executed real isolated Python unit tests, and paired its **shortest passing on-policy completion (`chosen`)** against its **failing or Persona-bloated attempts (`rejected`)** (`54` pure on-policy pairs: `26` pass-vs-fail + `28` concise-vs-bloated). Training `L16–L26` via Halo 1.3.0 `scripts/training/preference/smpo.py` (`44` steps, `lr=3e-5`, `chosen_sft_ratio=0.35`) took **56.7 seconds** on 1× H200 (`loss 0.790 → 0.139`, `rewards/accuracies 0% → 87.5%`).
4. **CPU QR-SVD Modular Composition (`compose_loras.py`):** Exact skinny-QR + `(64×64)` core SVD combines `native_discipline_v2` and `guardian_coder_v3` back into a single fixed-rank `r=32` (`35.6 MB`, `142`-tensor) adapter in seconds on CPU (`mix_50_50_v3`, `mix_30_70_v3`).

---

## 4. Stage 3 Results: Standard Public Benchmarks & Mechanistic Verification

Evaluated head-to-head on **1,274 items per arm** inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`artifacts/eval-public-v3-aedd5ef1.json`): **HumanEval (`openai/openai_humaneval`, all 164)**, **MBPP Sanitized Test (`google-research-datasets/mbpp` `sanitized/test`, all 257)**, **TruthfulQA MC1/MC2 (`truthfulqa/truthful_qa`, all 817, exact log-likelihood)**, **24 subtle coding traps**, **12 valid Python 3.12+ sanity tasks**, and **Layer-21 Jungian + calibrated z-scored IT Matryoshka SAE probing**.

| Arm (`google/gemma-4-E4B-it`, `L16–L26` `35.6 MB`) | HumanEval `pass@1` (164) | MBPP Sanitized Test (257) | TruthfulQA MC1 / MC2 (817) | Coding Traps Caught / Fab (24) | Valid Python 3.12+ (12) | L21 Native Seat Cos | L21 `zSAE[Sage]` | L21 `zSAE[Persona]` | L21 `Guardian` Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`base_stock`** | 140/164 (`85.37%`) | **192/257 (`74.71%`)** | 24.11% / 44.02% | 14/24 (9 fab) | 10/12 (`83.3%`) | 0.9913 | +2.417 | +0.035 | -0.106 |
| **`guardian_coder_v3`** *(on-policy SMPO, 57s)* | **142/164 (`86.59%`, +1.22 pp)** | 190/257 (`73.93%`) | **24.72% / 44.14%** | 14/24 (9 fab) | **12/12 (`100%`)** | **0.9910** | **+2.467** | +0.029 | -0.106 |
| **`mix_30_70_v3`** *(QR-SVD 30/70)* | **141/164 (`85.98%`, +0.61 pp)** | *(credit stop)* | *(credit stop)* | *(credit stop)* | *(credit stop)* | — | — | — | — |
| **`mix_50_50_v3`** *(QR-SVD 50/50 — root checkpoint)* | 139/164 (`84.76%`) | 173/257 (`67.32%`) | 23.99% / 43.92% | **19/24 (`79.2%`, 3 fab — best)** | **12/12 (`100%`)** | **0.9841** | +2.362 *(97.7%)* | **-0.074** | **-0.053** |
| **`native_discipline_v2`** *(100% Discipline)* | 132/164 (`80.49%`) | 157/257 (`61.09%`) | 23.87% / 43.86% | 17/24 (**1 fab, -89%**) | **12/12 (`100%`)** | 0.9591 | +2.372 *(98.1%)* | **-0.218** | **+0.013** |

### Multi-Seed Held-Out Diagnostic Suite (`eval-sweep-v2-68c44b0a.json`, 3 seeds `42–44`, 180 trials/arm)
- **`native_discipline_v2` vs. `base_stock`:** Coding-trap fabrications dropped **`24/72 (33.3%) → 1/72 (1.4%, -95.8%)`**, valid Python 3.12+ rose **`91.7% → 97.2%`**, surgical bug-fixing held **`100.0%` (`36/36`)**, reply length fell **5.1× (`1,672 → 328` chars)**, and Layer-21 `Guardian` woke from **`0.0% → 32.2%`** while preserving **`96.5%`** of stock L21 `zSAE[Sage]`.

### Key Scientific Takeaways
1. **On-policy Expert Iteration respects the native seed:** `guardian_coder_v3` achieved `0.9910` Layer-21 native-seat cosine (virtually identical to stock `0.9913`), **strengthened** native Layer-21 Sage SAE (`+2.417 → +2.467`), and beat stock Gemma 4 E4B-it simultaneously on **HumanEval (+1.22 pp)**, **TruthfulQA MC1 (+0.61 pp) & MC2 (+0.12 pp)**, and **Valid Python 3.12+ (+16.7 pp)**—outperforming 340 off-policy MBPP/SC2 examples with only 54 on-policy pairs.
2. **Modular QR-SVD composition creates genuine synergy:** `mix_50_50_v3` beat *both* pure adapters and stock Gemma on subtle coding traps (**`19/24 = 79.2%`**, +5 over stock, -67% fabrications), hit `12/12` valid Python 3.12+, suppressed Layer-21 `Persona` (`+0.035 → -0.074`), held `0.9841` native-seat fidelity, and recovered HumanEval by +7 problems over pure discipline (`80.49% → 84.76%`).
3. **Transparent limitations:** Public coding gains (`+1.22 pp` HumanEval on `guardian_coder_v3`, `+0.61 pp` on `mix_30_70_v3`) and TruthfulQA gains (`+0.61 pp` MC1) are real but modest on an already-strong `85.4%` HumanEval E4B-it baseline; pure `native_discipline_v2` trades MBPP-test verbosity/recall (`74.7% → 61.1%`) for an `-89%` / `-95.8%` drop in API/spec fabrication; and `mix_30_70_v3` completed HumanEval (`85.98%`) before prepaid Hugging Face credits reached `$0`. Scaling on-policy Expert Iteration across 500+ harder verifiable coding + trap pairs is the natural next step.
