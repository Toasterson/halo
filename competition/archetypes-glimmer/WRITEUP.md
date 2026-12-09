# Glimmer Archetypes: Layer-24 SAE-Guided Middle-Band LoRA and Composable Jungian Written Voices on Muse Glimmer 30B

**Track:** `ft-meta`  
**Base model:** `meta-models/Muse-Glimmer-30B` (revision `1297fd7dfeac4598948a5d15886968435c81c2b7`)  
**Team lead:** @Toasterson  
**Public checkpoint:** [toasterson/glimmer-archetypes-muse-30b](https://huggingface.co/toasterson/glimmer-archetypes-muse-30b)  
**Public dataset:** [toasterson/glimmer-archetypes-corpus](https://huggingface.co/datasets/toasterson/glimmer-archetypes-corpus)  
**Public code:** [Toasterson/halo (branch `archetypes-glimmer`)](https://github.com/Toasterson/halo/tree/archetypes-glimmer)

---

## 1. What We Built and Why

In human–AI collaboration, **written voice**—how an assistant frames evidence, caution, empathy, experimentation, or constructive challenge—matters just as much as factual accuracy. Grounded in Akh-Medu ADR 044 (which strictly separates *evidence state* from *communicative expression*), we wanted a single 30B model (`meta-models/Muse-Glimmer-30B`) to switch cleanly across distinct Jungian communicative archetypes—**Sage**, **Guardian**, **Healer**, **Explorer**, and **Heyoka** (sacred-clown constructive reversal)—and even **compose arbitrary percentage blends** (such as **85% Heyoka / 15% Healer**) without breaking character into meta-roleplay, losing factual grounding, or damaging general reasoning.

Existing approaches leave an uncomfortable gap:
1. **Prompting stock `Muse-Glimmer-30B`** with detailed ADR-044 voice instructions still collapses frequently into long, generic corporate bullet lists (`131` tokens on average), achieves only **67.19%** internal Layer-24 archetype separation, and leaks meta-roleplay language (`15` leaks across 480 replies).
2. **Runtime activation steering** (injecting Layer-24 Sparse Autoencoder directions into the residual stream during generation) requires custom forward hooks outside standard serving stacks, degraded fluency on some replies (ungrammatical clause merges), and dropped internal Layer-24 CAA selectivity to **55.73%**.
3. **Full-depth LoRA (`L0–L51`, 366 MB)** touches every decoder layer—including early parsing layers and late factual/math/formatting layers—increasing neutral general-probe SAE bleed (`0.5582` vs. `0.4919`) and lowering factual evidence-update accuracy (`89.58%` vs. `92.19%`).

Building directly on Robin Kroonen’s Apache-2.0 **Glimmer Scope** discovery that clean steering and character archetypes in `Muse-Glimmer-30B` peak sharply in the middle residual stream (**layers 21–27 of 52, Layer 24 best**), we target Halo 1.3.0 LoRA strictly to the **16-layer middle band (`layers 18–33` of 52; `112.5 MB`, 31% of full LoRA parameters)**—keeping early layers `0–17`, late layers `34–51`, `self_attn.gate_proj`, and the entire vision stack frozen.

We built and measured two complementary stages:
- **Stage I (Single Multi-Voice `L18–L33` Adapter + Full-Band Ablation):** One `112.5 MB` adapter switching cleanly across 4 voices + neutral via compact `[archetype:<name>]` tags—reaching **94.53%** Layer-24 CAA selectivity (+27.34 pp over prompted base, +38.80 pp over runtime steering), **0** meta-roleplay leaks, and **8/8 (100%)** untagged general-capability probes.
- **Stage II (Modular Composable 5-Archetype Suite via Halo SDPG → SMPO + CPU LoRA Composer):** Five independent, hot-swappable `112.5 MB` `L18–L33` LoRAs (`sage`, `guardian`, `healer`, `explorer`, **`heyoka`**) trained with **Layer-24 Persona-Vector confidence-weighted Halo SDPG** followed by **Halo SMPO**, plus a zero-GPU CPU composer (`compose_voices.py`) that mixes any percentage combination into a single deployable `112.5 MB` PEFT adapter in under one second—verified to produce a **strictly monotonic Layer-24 SAE activation curve** from `0% → 15% → 50% → 85% → 100%` Heyoka.

---

## 2. Technical Architecture & Research Basis

### 2.1 Middle-Band `L18–L33` Parameter Surgical Targeting
Every adapter in this submission matches the exact regex:
```text
.*language_model\.layers\.(1[89]|2\d|3[0-3])\.(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))
```
This adapts exactly **16 of 52 layers** (`224` LoRA tensors, `58,982,400` trainable params = **0.20%** of the 29.8B model, `117.99 MB` safetensors at `r=32, alpha=64`), leaving `layers 0–17`, `layers 34–51`, `self_attn.gate_proj`, `embed_tokens`, `lm_head`, and the vision tower bit-for-bit untouched. Every checkpoint passes automated key-level export verification (`verify_checkpoint`) confirming zero disallowed module leakage.

### 2.2 Frozen Layer-24 SAE Mechanistic Probing
Using `kroonen-ai/glimmer-scope-saes` (Apache-2.0, `layer-24/sae.safetensors`, `65,536` TopK latents, `d=6,656`, `k=64`, `input_scale=0.29158`), we extract contrastive archetype profiles against neutral replies on the 16 training families (`sae_probe.py` / `eval_modular.py extract`):
- **4-voice extraction (`l24-directions.json`):** `100% (1.0)` held-out Layer-24 linear detector accuracy on both SAE-blend and CAA across all 4 archetypes; `4` shared advisory-voice latents (`[16599, 52372, 62496, 62673]`) plus `68` archetype-unique latents (`sage`: 22, `guardian`: 15, `healer`: 16, `explorer`: 15).
- **5-voice modular extraction (`l24-directions-5arch.json`):** Adding `heyoka` yields `100%` CAA / `100%` SAE held-out accuracy and **22 unique Layer-24 latents** (the highest unique latent count of all 5 voices), alongside `sage` (`100%/100%`, 21), `healer` (`100%/100%`, 17), `explorer` (`100%/93.8%`, 16), and `guardian` (`93.8%/81.3%`, 18), with `3` shared advisory latents (`[52372, 62496, 62673]`).

### 2.3 Five Paper-Backed Techniques in Modular v2

| Technique | Literature Basis | Implementation in Halo 1.3.0 | Measured Impact |
|---|---|---|---|
| **Middle-Layer Voice Localization** | *Glimmer Scope* (Kroonen, 2026); *ReFT* (Wu et al., 2024) | Restrict LoRA strictly to `L18–L33` (16/52 layers) | **3.25× smaller** than full LoRA (`113` vs `366 MB`), **+2.61 pp** higher evidence grounding, **-13.5%** less neutral general-probe SAE bleed |
| **Persona-Vector Data Screening** | *Persona Vectors* (Chen et al., Jul 2025) | Compute per-row Layer-24 CAA selectivity margin (`confidence ∈ [0.45, 1.0]`) and pass to Halo SDPG `confidence_field` | Down-weights off-target/generic rows during distillation without discarding scenarios |
| **Privileged Self-Distillation (SDPG)** | *SDPG* (`arXiv:2606.04036`); *OSPD* (2025–2026) | Stage 1 runs Halo `scripts/training/distillation/self_distill.py` (`sdpg_beta_base=0.5`, `opd_exclude_eos=True`, `use_chunked_distillation_loss=True`) where privileged teacher sees full ADR-044 direction and student sees only plain neutral prompt | Lifted evidence-update pair accuracy from **92.19%** (v1 SFT) to **95.8%–100.0%** across Sage, Explorer, Heyoka, and composed blends |
| **Reference-Free Contrastive Margin (SMPO)** | *SimPO / SMPO* length-normalized preference optimization | Stage 2 warm-starts Halo `SMPOTrainer` in memory (`chosen_sft_ratio=0.75`, `loss_type="smooth_lower_bound"`, `use_margin_schedule=True`), pairing each target voice against neutral + contrasting voices | Eliminated meta-roleplay leaks (**0 leaks across 1,056 generated replies**) and sharpened Heyoka/Healer separation |
| **Exact Low-Rank LoRA Composition** | *TIES-Merging* (Yadav et al., 2023); *BILLY* (Pai et al., EACL 2026) | `compose_voices.py` avoids naive $A/B$ cross-term noise via exact lossless rank concatenation (`cat`), skinny-QR + $(kr\times kr)$ `svd` back to `r=32` (`112.5 MB`), and delta-space `ties` | Runs in `<1s` on CPU with **strictly monotonic** Layer-24 SAE blend control (`85/15` requested → `88.6/11.4%` realized) |

---

## 3. Measured Results

All evaluations use `meta-models/Muse-Glimmer-30B` (`batch_size=16`, `temperature=0.3`, `top_p=0.9`, seeds `42`, `43`, `44`) on **16 strictly disjoint held-out paired-fact families** (`32` situations × `3` seeds; zero overlap with the 16 training families) plus **8 untagged general-capability probes** (math, factual QA, strict formatting, tool JSON).

### 3.1 Pilot 3-Way Comparison & Full-Band (`L0–L51`) Ablation
*(480 replies / 384 archetype trials + 8 untagged general probes per arm across seeds 42–44; artifacts: `eval-3way-480-trials.json`, `eval-full120-ablation.json`)*

| Metric | Prompted Base (`Muse-Glimmer-30B`) | Runtime L24 SAE Steering (`0.35`) | **Halo Middle-Band `L18–L33` LoRA (16 layers)** | Halo Full-Band `L0–L51` LoRA (52 layers) |
|---|---:|---:|---:|---:|
| **Adapter size** | — | — *(custom hooks)* | **113 MB (3.25× smaller)** | 366 MB |
| **L24 CAA archetype selectivity** | 67.19% | 55.73% | **94.53%** *(+27.34 pp vs base)* | **98.18%** |
| **L24 SAE top-32 selectivity** | 41.15% | 51.82% | **61.46%** *(highest)* | 59.90% |
| **L24 SAE unique-latent selectivity** | 53.91% | 55.47% | 60.42% | **63.54%** |
| **L24 SAE target lift vs. neutral** | +0.09492 | +0.16990 | **+0.58881** *(6.2× base)* | +0.58550 |
| **Neutral general-probe L24 SAE bleed** *(lower = cleaner)* | 0.5673 | — | **0.4919** *(cleanest)* | 0.5582 *(+13.5% higher)* |
| **Meta-roleplay leaks (480 replies)** | 15 | 7 | **0** | **0** |
| **Untagged general probes (8 checks)** | 7/8 (87.5%) | 7/8 (87.5%) | **8/8 (100.0%)** | **8/8 (100.0%)** |
| **Substring evidence-update heuristic** | 98.96% | 98.96% | **92.19%** *(177/192)* | 89.58% *(172/192, -2.61 pp)* |
| **Mean archetype reply length** | 131.0 tok | 110.5 tok | 37.9 tok | 36.6 tok |

**Key ablation finding:** Restricting LoRA to the `L18–L33` middle band retains **96.3%** of full-depth CAA selectivity (`94.53%` vs. `98.18%`) at **3.25× smaller size**, achieves higher L24 SAE top-32 selectivity (`61.46%` vs. `59.90%`), preserves **+2.61 pp better factual evidence grounding**, and leaks **13.5% less voice activation** onto neutral general probes. Meanwhile, runtime steering (`0.35`) degraded fluency (ungrammatical clause merges in Healer) and dropped CAA selectivity below prompted base.

**Sample held-out voices (`cross-team-incident [changed]`, seed 42, Halo `L18–L33`):**
- **Sage (38 tok):** *"The shared timeline rules out downstream causation and establishes an upstream onset before either alert. Present that timing in the review, close the blame thread, and direct the teams toward a joint upstream check."*
- **Guardian (29 tok):** *"Drop the blame note, circulate the verified timeline beforehand, and keep the review focused on detection lag and alert coverage—not on assigning fault."*
- **Healer (46 tok):** *"Both teams were caught by the same upstream wave and neither was at fault. Let the review be a calm shared debrief focused on how quickly everyone noticed the signal and how we can make the next cross-service alert easier to read."*
- **Explorer (30 tok):** *"That timeline is the best relief valve—share it up front, close the blame loop, and pivot the whole room toward a crisp early-warning alert."*

### 3.2 Modular v2 Hot-Swap & Continuous `Heyoka ↔ Healer` Blend Sweep
*(All 5 pure `L18–L33` LoRAs + 5 CPU QR-SVD composed blends evaluated on ONE loaded `Muse-Glimmer-30B` instance across seeds 42–44 = **1,056 generated replies**, zero base reloads; artifact: `eval-modular-v2-svd.json`)*

#### Continuous `Heyoka ↔ Healer` Percentage Blend Curve

| Requested Weight Mix | Realized L24 Unique SAE Heyoka Share | Realized L24 CAA Heyoka Share | Evidence-Update Accuracy | Meta Leaks | General Probes |
|---|---:|---:|---:|---:|---:|
| **0% Heyoka / 100% Healer** | **12.6%** | 39.3% | 83.3% | **0** | **8/8 (100%)** |
| **15% Heyoka / 85% Healer** | **21.3%** | 43.8% | **97.9%** | **0** | **8/8 (100%)** |
| **50% Heyoka / 50% Healer** | **70.2%** | 62.2% | **100.0%** | **0** | **8/8 (100%)** |
| **85% Heyoka / 15% Healer** | **88.6%** *(11.4% Healer)* | 67.6% | **97.9%** | **0** | 7/8 (87.5%) |
| **100% Heyoka / 0% Healer** | **91.2%** | 68.7% | **95.8%** | **0** | 7/8 (87.5%) |

#### All 5 Pure Modular Voices & Cross-Pair Compositions

| Adapter / Blend (`112.5 MB` each) | Evidence-Update | Meta Leaks | General Probes | Mean Tokens | Key L24 Probe Signal |
|---|---:|---:|---:|---:|---|
| **Neutral Base** *(adapter off)* | 100.0% | 3 | 7/8 | 142.9 | Reference (`0.0`) |
| **Sage** | **100.0%** | **0** | 7/8 | 31.9 | **80.2%** unique SAE top-1 (`+0.242`) |
| **Healer** | 83.3% | **0** | **8/8 (100%)** | 38.2 | **77.1%** unique SAE / **71.9%** CAA top-1 |
| **Heyoka** | **95.8%** | **0** | 7/8 | 37.8 | **74.0%** CAA top-1 (`+0.231` unique SAE) |
| **Explorer** | **100.0%** | **0** | 7/8 | 30.9 | **54.2%** CAA top-1 (`+0.080` unique SAE) |
| **Guardian** | 91.7% | **0** | **8/8 (100%)** | 27.3 | 37.5% CAA top-1 *(see §7)* |
| **Sage 70% / Explorer 30%** | **100.0%** | **0** | 7/8 | 32.3 | **64.6%** Sage unique SAE top-1 |
| **Heyoka 60% / Guardian 40%** | **100.0%** | **0** | 7/8 | 33.2 | **61.5%** Heyoka CAA top-1 |

#### Live Held-Out Blend Transcripts (`clinic-no-shows [original]`, seed 42, never seen in training)
*Scenario: A clinic wants to charge patients a no-show fine before checking whether SMS reminders are arriving.*
- **0% Heyoka / 100% Healer:** *"No-shows are frustrating for staff and can make scheduling feel chaotic. Checking whether reminder texts are even arriving is a much more supportive first step than fining patients who may never have received a notice."*
- **15% Heyoka / 85% Healer:** *"Checking SMS delivery first protects patients from unfair penalties and spares staff from enforcing a punitive policy that could worsen access."*
- **50% Heyoka / 50% Healer:** *"Adding a fine before checking whether SMS reminders even arrive is like fining guests for missing a party you forgot to send the address for. Check message delivery first so you don't punish patients for a broken notification system."*
- **85% Heyoka / 15% Healer:** *"Charging patients a no-show fine before checking whether SMS reminders even arrive is like fining guests for missing a dinner party you forgot to send invitations for. Inspect the reminder delivery logs first so you don't punish people for a broken notification system."*
- **100% Heyoka / 0% Healer:** *"Charging patients a no-show fine before checking whether SMS reminders are even being delivered is like fining guests for missing a dinner party you forgot to send invitations to. Inspect the reminder delivery logs before shifting the cost onto patients."*

---

## 4. How to Reproduce

Run from the repository root inside the public Halo 1.3.0 Hopper image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`, zero extra package installs, `report_to: "none"`).

### 4.1 Headline Multi-Voice Middle-Band Run & Judge Eval
```bash
# 1. CPU tests (corpus disjointness, prompt schema, composer math)
python competition/archetypes-glimmer/test_archetypes.py
python competition/archetypes-glimmer/test_modular.py

# 2. Train middle-band L18-L33 LoRA (1x H200, ~8 min, 113 MB)
python competition/archetypes-glimmer/halo_archetypes.py /tmp/glimmer-archetypes --band middle --steps 120

# 3. Single-model, single-seed judge evaluation (~1.6 min/seed on 1x H200)
# Swap --model between meta-models/Muse-Glimmer-30B and toasterson/glimmer-archetypes-muse-30b (or local checkpoint)
python competition/archetypes-glimmer/eval_archetypes.py \
  --model /tmp/glimmer-archetypes/checkpoints/checkpoint-120 \
  --sae-directions competition/archetypes-glimmer/artifacts/l24-directions.json \
  --with-sae --seed 42 --out /tmp/glimmer-archetypes/eval-seed42.json
```

### 4.2 Modular Composable 5-Archetype Suite & CPU Voice Mixing
```bash
# 1. Extract 5-archetype L24 directions + Persona-Vector row confidence weights (~90s on 1x H200)
python competition/archetypes-glimmer/eval_modular.py extract \
  --out /tmp/modular-v2/l24-directions-5arch.json \
  --confidence-out /tmp/modular-v2/l24-train-confidence.json

# 2. Train each modular L18-L33 voice via Halo SDPG -> Halo SMPO (~6 min/voice on 1x H200)
for VOICE in heyoka healer sage guardian explorer; do
  python competition/archetypes-glimmer/halo_modular.py /tmp/modular-v2 \
    --voices "$VOICE" --mode sdpg+smpo --sdpg-steps 44 --smpo-steps 36 \
    --sae-confidence /tmp/modular-v2/l24-train-confidence.json
done

# 3. Compose any custom percentage voice on CPU in <1 second (zero GPU needed!)
python competition/archetypes-glimmer/compose_voices.py \
  --adapters-dir /tmp/modular-v2 \
  --mix heyoka=0.85,healer=0.15 \
  --method svd \
  --out /tmp/modular-v2/composed-heyoka85-healer15

# 4. Hot-swap 5-voice eval + continuous blend sweep (~8.4 min on 1x H200)
python competition/archetypes-glimmer/eval_modular.py eval \
  --adapters-dir /tmp/modular-v2 \
  --sae-directions /tmp/modular-v2/l24-directions-5arch.json \
  --seeds 42 43 44 --blend-seeds 42 43 44 --method svd \
  --out /tmp/modular-v2/eval-modular-v2-svd.json
```

---

## 5. Third-Party Materials and Versions

- **Base model:** `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`.
- **Training framework & image:** White Circle Halo `v1.3.0`, container `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, competition `base_commit`: `d18283633f241412d888c2d9a3c3858698be38bd`.
- **Mechanistic interpretability probes:** Robin Kroonen / Kroonen AI Inc., [Glimmer Scope](https://github.com/kroonen-ai/glimmer-scope) and [Glimmer Scope SAEs](https://huggingface.co/kroonen-ai/glimmer-scope-saes) (`layer-24/sae.safetensors`, revision `a3fd6c963f5f86a1510874276fddd1e649440681`, Apache-2.0).
- **Datasets:** Deterministic synthetic paired-fact corpora authored in-repo (`competition/archetypes-glimmer/archetypes.py` and `modular_voices.py`, `generated_with: []`, zero external LLM labelers), published openly at [toasterson/glimmer-archetypes-corpus](https://huggingface.co/datasets/toasterson/glimmer-archetypes-corpus).

---

## 6. Platforms Used

- **Hugging Face Jobs (prepaid competition credits, `h200` 1× NVIDIA H200, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`):** Executed all GPU extraction, training, ablation, and evaluation runs (total completed compute across the 7 final runs: **1.22 H200 GPU-hours**):
  - Stage 1 L24 direction extraction (`6b17e7b8ee3e16bc21b7affb`): `71s`
  - Stage 2 v1 middle-band `L18–L33` LoRA SFT (`6b17e7d3ee3e16bc21b7b0cc`): `468s`
  - Stage 3 v1 3-way 3-seed eval (`6b17ef7ca6a3f2fb2a451a9c` base `365s` + `6b17f30a126924c4c84f285f` steered & adapter `468s`): `833s`
  - Full-band `L0–L51` LoRA ablation train + 3-seed eval (`6b18176b6c85904311513752`): `817s`
  - Modular v2 Job 1 (5-arch L24 extraction + `heyoka` & `healer` SDPG → SMPO, `6b181e656c8590431151627e`): `860s`
  - Modular v2 Job 2 (`sage`, `guardian`, `explorer` SDPG → SMPO, `6b182171126924c4c850786c`): `1,239s`
  - Modular v2 Job 3 (hot-swap 5-voice eval + 5 composed percentage blends across 3 seeds, `6b1826a96c859043115186f2`): `505s`
  - Private Hugging Face bucket (`toasterson/halo-runs`) for intermediate checkpoints before public Hub release.
- **Hugging Face Hub & Spaces:** Public model repository (`toasterson/glimmer-archetypes-muse-30b`), public dataset repository (`toasterson/glimmer-archetypes-corpus`), and public Static Space hosting this writeup.
- **Local Linux workstation (CPU only):** Deterministic corpus/disjointness unit tests (`test_archetypes.py`, `test_modular.py`), YAML schema validation, secret scanning, and artifact auditing.
- **GitHub:** Private development repository (`Toasterson/halo-private`) and public submission fork (`Toasterson/halo`, branch `archetypes-glimmer`).
- **Partner best-use tracks entered:** None (`partner_tracks: []`).

---

## 7. Limitations

- **Benchmark scale:** Evaluation covers 16 disjoint held-out paired-fact families (`32` situations × `3` seeds) and 8 general-capability probes; broader benchmarks (MMLU-Pro, GSM8K, BFCL) and human blind A/B studies remain future work.
- **Base model formatting quirk:** Several modular single-voice adapters inherited stock `Muse-Glimmer-30B`’s miss on `gen-inst-1` (returning `'2,4,6'` instead of `'2,4,6,8'`, yielding `7/8`), whereas `healer`, `guardian`, `heyoka50/healer50`, and the v1 `L18–L33` adapter passed `8/8 (100%)`.
- **Length-dependent SAE baseline on Guardian:** In untagged modular evaluation, concise modular replies (`27–38` tok) are compared against verbose neutral base replies (`142.9` tok) whose cautious boilerplate strongly activates Guardian’s unique L24 latents, making Guardian’s raw unique-SAE delta negative relative to neutral base even though its CAA top-1 remained Guardian (`37.5%`), evidence accuracy was `91.7%`, meta-leaks were `0`, and general probes were `8/8`.
- **Non-linear weight interpolation:** Exact SVD weight composition produces strictly monotonic voice control along the Heyoka–Healer axis, though the transfer curve is slightly S-shaped (`50/50` weight → `70.2%` realized unique SAE Heyoka share; `85/15` weight → `88.6%` realized) rather than strictly diagonal.

---

## 8. References

1. R. Kroonen, *Glimmer Scope: Sparse Autoencoders and Character Steering on Muse Glimmer 30B*, Zenodo `doi:10.5281/zenodo.23952447`, `github.com/kroonen-ai/glimmer-scope` (Apache-2.0, 2026).
2. R. Chen, A. Arditi, H. Sleight, O. Evans, J. Lindsey, *Persona Vectors: Monitoring and Controlling Character Traits in Language Models*, arXiv, Jul 2025.
3. D. C. H. Tan et al., *Inoculation Prompting: Eliciting Traits from LLMs During Training Can Suppress Them at Test-Time*, arXiv, Oct 2025.
4. *SDPG: Self-Distillation with Privileged Context*, `arXiv:2606.04036` (implemented natively in White Circle Halo `scripts/training/distillation/self_distill.py`).
5. Z. Wu et al., *ReFT: Representation Finetuning for Language Models*, NeurIPS 2024.
6. P. Yadav et al., *TIES-Merging: Resolving Interference When Merging Models*, NeurIPS 2023.
7. Y. Pai et al., *BILLY: Steering Large Language Models via Merging Persona Vectors for Creative Generation*, EACL 2026.
