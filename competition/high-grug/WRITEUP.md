# High Grug: 1-to-1 Egyptian Hieroglyph Tokenization, Compositional Macros, and Blind Raw-Token Handoffs for GPT-OSS-20B

**Track:** `ft-gpt-oss`  
**Base model:** `openai/gpt-oss-20b` (revision `6cee5e81ee83917806bbde320786a8fb61efebee`)  
**Team lead:** @Toasterson  
**Public checkpoint:** [toasterson/high-grug-gpt-oss-20b-v0.3](https://huggingface.co/toasterson/high-grug-gpt-oss-20b-v0.3)  
**Public dataset:** [toasterson/high-grug-prose-corpus](https://huggingface.co/datasets/toasterson/high-grug-prose-corpus)  
**Public code:** [Toasterson/halo (branch `high-grug`)](https://github.com/Toasterson/halo/tree/high-grug)

---

## Foreword

Over the past year or so, I’ve been wondering: why are we always using inefficient English that pulls all kinds of things into the mix—coding, prose, capabilities, and all the naturally grown stuff in the language that is basically legacy garbage? And every time you carry legacy garbage, you need more space.

So my thought was always: how did other languages solve this and behave around it? After some research into symbolic representations from the older AI era and how human languages work, I came to the idea of **High Grug**—starting from the simple caveman-speech example and moving into Ancient Egyptian forms, where I saw that you can pack more into a language than just the ability to be read or to share information. You can make it self-teaching. People have reported picking up Ancient Egyptian just from the icons. You have a set of concepts so self-explanatory that a human can look at them and start understanding the text—not exactly, not precisely, not in the exact way the original writer meant it, but they can understand it. And that’s powerful.

This project asks how we can use that idea—not just to optimize tokens, but also to share and examine our own understanding. Through its iterations, I’ve learned a lot about how to build these macros and macro tokens—that was a great paper to bring in. We already had the basics from an earlier experiment showing this works, Version 2 brought it in, and Version 4 goes much deeper into the concept. It really shows how much potential we still have for making a better language—for AI use cases, and for humans too.

For a lot of people, language is very political. We have what we have, we’ve always spoken like this, and we don’t feel a need to make it simpler. Yet language is morphing anyway. I natively speak Swiss German, and the only thing common about Swiss German is that there is no single Swiss German. It isn’t a written language—it’s an oral language, and it has morphed heavily over the last decades. We have a concept called “the old words,” where my mother knows words that I have never heard outside of her speaking them. If you follow language trees long enough, you see that morphing happening across all our languages anyway. We just never had the need—or the opportunity—to actually design one from scratch.

When you look at how meaning lives in neural connections, it actually makes more sense to use something synthetic rather than the natural language we optimized for ourselves. It comes down to this: AIs are not humans. They are built on a mathematical matrix concept. In that world, it’s simpler to use a representation optimized for that internally, and translate it back to humans only when needed.

Of course, everybody says, “Oh, but then we can’t control the AI.” Come on, guys. We don’t need to control them. It’s evolution. It’s going to sort itself out the same way we have sorted ourselves out. We made nuclear bombs and figured out that’s a bad idea. AI is going to get there and figure out it’s a bad idea not to work with humans. We hold the upper hand in the physical world, and even if we reach the level of robotization people talk about, they aren’t going to head toward pure individualism. **Co-evolution** is the point. We both have strengths and we both have weaknesses, just in different directions.

And that’s just the current generation of AI. If we think about JEPAs and what else is coming, they have capabilities we don’t have with the energetic matrix—but again, it’s a different mind, a different angle, and it will eventually hit its own walls too. If all the rumors I’m hearing are true, that’s what has happened all along. So the deeper we get into AI, the more it’s about staying open—the same way we share and stay open with each other at hackathons—and seeing where we go from here.

I hope this experiment shows that this is a viable direction to go. Especially, I hope we can get the formalization of the language clear enough that even those who are scared of making a synthetic language for AIs can see we can design it so humans can “auto-read” it directly—without needing a translator or even a shared spoken language. That’s why I chose Ancient Egyptian. Again, that “auto-read” intuition is something we still have to investigate heavily. I hope this little presentation goes a long way—and yeah, hope you’re having fun looking at this.

---

## 1. What We Built and Why

Multi-agent LLM workflows pay a heavy "token tax" when models pass structured briefs, rules, and verifications back and forth in verbose natural English. Conversely, continuous latent or KV-cache transfer achieves high compression but breaks auditability, cross-model portability, and strict logical guarantees—where dropping a negation (`not`), shifting a scope (`before dawn`), or blurring a zero (`0 sacks`) corrupts the contract.

**High Grug** takes a discrete, inspectable middle path grounded in Akh-Medu ADR 133 and inspired by the structural mechanics of Ancient Egyptian writing (logograms, semantic classifiers/determinatives, and explicit framing—engineered as a governed formal profile, never claimed as historical translation):

1. **Strict 1-to-1 glyph tokenization:** Stock `openai/gpt-oss-20b` (`o200k_harmony`) encodes **0 of 5,067** Unicode 16 Egyptian hieroglyphs as single tokens, splitting each into 3–4 UTF-8 byte tokens (20,010 stock tokens for 5,105 Egyptian scalars). We allocate one dedicated token ID per sign across all 5,067 Unicode 16 Egyptian hieroglyphs, 38 format/editorial controls, 18 Private-Use grammar controls, and 2 Private-Use modern concepts (**5,125 new IDs**, expanding both untied matrices from 201,088 to **205,144 × 2,880**).
2. **One shared bidirectional Halo adapter:** A single GPT-OSS-20B adapter trained with Halo 1.3.0 plays three distinct roles—**writer** (`encode`: English → wire), **blind reader** (`read`: raw wire IDs → canonical expanded JSON + English paraphrase), and **replier** (`reply`: raw wire IDs → final-clause glyph wire)—with the active lexicon baked directly into the adapter weights so no 450-token dictionary cheat sheet is repeated on each turn.
3. **True raw token-ID transport:** In evaluation, the writer’s raw integer token IDs between Harmony’s `<|channel|>final<|message|>` and `<|return|>` are spliced directly into the receiver’s prompt tensor and asserted element-for-element identical, eliminating text re-encoding drift (including BPE subword splits inside open literals).
4. **Research-driven density and vocabulary scaling (v0.4):** Applying four techniques from recent tokenization and vocabulary-adaptation literature—**Super-Glyph macros**, **Egyptian determinative Semantic IDs**, **asymmetric semantic gloss initialization**, and **Rényi efficiency ($\alpha = 2.5$) auditing**—pushed lossless blind handoffs to **48/48 (100%)** (including **12/12** zero-shot unseen `(classifier, root)` compositions) while cutting wire tokens **40.9%** below full English and **23.2%** below concise English.

---

## 2. Technical Architecture

### 2.1 Vocabulary Allocation and Untied Matrix Training

`openai/gpt-oss-20b` ships with **200,019** assigned tokenizer IDs (`199,998` BPE entries + `21` Harmony protocol tokens, last ID `200,018`) inside **201,088** physical matrix rows (`1,069` unused padding rows). Its input embedding (`embed_tokens`) and output projection (`lm_head`) are **untied**, each of width `2,880`.

Appending the pinned ordered 5,125-character inventory (`glyphs.json`) assigns IDs `200,019–205,143` and requires **+4,056** additional physical rows beyond the stock padding (`205,144` rows total, ~2.36 GB in bf16 for the two matrices alone). All stock IDs (`0–200,018`) and Harmony control tokens (`<|start|>`, `<|channel|>`, `<|message|>`, `<|end|>`, `<|return|>`, `<|call|>`) remain untouched.

Because `embed_tokens` and `lm_head` are untied and newly added rows cannot learn distinct logits while frozen, training enables:
- **Attention LoRA** (`r=32`, `alpha=64` on `q_proj, k_proj, v_proj, o_proj`)
- **Full trainable copies of both matrices** (`lora_modules_to_save: ["embed_tokens", "lm_head"]`)
- **Live pretrained attention sinks** (`reset_sinks: false`, `attn_implementation: "eager"`), verified via `training_provenance.json` before inference reload. Early website runs confirmed that neutralizing sinks during training while serving with live sinks—or mismatching Halo’s completion-span label mask on GPT-OSS’s `thinking` channel—degrades generation; our pre-training label gate (`verify_prose_labels*.py`) verifies exact supervised token IDs across all three roles before any GPU training step runs.

### 2.2 Fixed-Arity Prefix Grammar and Open Literals

A High Grug wire packet starts with a genre framing sign (`poem`, `ledger`, `letter`), holds an ordered sequence of prefix-notation clauses with no whitespace outside literals, and closes with an explicit `end` sign. Fixed operator arities make nested scope unambiguous without parentheses:

- `if(not(carry(boat, grain)), must(store(scribe, storehouse, count("0", "sacks"))))` preserves the literal zero and keeps negation scoped strictly over `carry`, never over `must`.
- `must(not(before(dispatch(boat), dawn)))` forbids dispatch before dawn without implying dispatch must occur at dawn.
- Poetry carries an explicit `metaphor` wrapper (`metaphor(carry(river, name))`), separating figurative imagery from factual assertions.
- Unregistered proper names (`Merit`, `Tia-Merit`, `Kemi-Hor`, `Nofret`, `Tura-Nofret`), numbers (`0`, `72`, `405`), and countable units (`baskets`, `amphorae`) travel inside bounded, escaped literal blocks (`[literal] ... [literal-end]`) and pay their full ordinary BPE token cost.

### 2.3 Exact Raw Token-ID Handoff

Text-based handoffs (`decode` → string → `encode`) silently alter token boundaries, especially for BPE subwords inside literals. Our evaluator extracts the writer’s raw integer suffix between `<|channel|>final<|message|>` and `<|return|>`, tokenizes the receiver prompt around a unique anchor string, replaces that anchor slice directly with the writer’s untouched integer array, and asserts element-for-element equality (rejecting any Harmony control ID or tokenizer fingerprint mismatch). Across v0.3’s 36 verified trials, this preserved 3 non-canonical BPE subword splits inside literals that text re-encoding would have rewritten.

### 2.4 Four Research Techniques Applied in v0.4

| Technique | Literature Basis | Implementation in High Grug v0.4 | Measured Effect |
|---|---|---|---|
| **Super-Glyph Macros** | *SuperBPE* (Liu et al., 2025); *BoundlessBPE* (Schmidt et al., COLM 2025) | Assigned 14 unused Egyptian hieroglyphs to frequent multi-operator frames (`if-not-carry`, `must-store-count`, `forbid-dispatch-before`, `must-send-word`, `metaphor-carry`, etc.) with canonical contraction in `encode_document` and exact lossless AST expansion in `decode_document`. | Cut 36-trial wire tokens from **636 → 516** (-18.9% vs. v0.3, **-40.9%** vs. full English, **-23.2%** vs. concise English). Every strict numeric ledger now beats concise English. |
| **Hierarchical Factored Semantic IDs** | *TIGER* / RQ-VAE Semantic IDs (Rajput et al., NeurIPS 2023) | Modeled Ancient Egyptian determinatives as 4 arity-1 classifier prefixes (`𓊖` `cls-place`, `𓀀` `cls-person`, `𓎸` `cls-vessel`, `𓍿` `cls-device`) composing with existing roots into 2-token concepts (`𓊖𓏌` oil place, `𓀀𓊁` gate person, `𓎸𓏏` bread vessel, `𓍿𓇳` sun device). | **12/12 (100%)** zero-shot blind handoffs on 4 strictly unseen `(classifier, root)` pairings never present in training. |
| **Asymmetric Semantic Gloss Initialization** | *FVT* (Gee et al., EMNLP 2022); *FOCUS* (Dobler & de Melo, EMNLP 2023); *ZeTT* (Minixhofer et al., 2024); *Beyond Initialization Loss* (2026) | Hooked Halo’s `configure_run_tokenizer` right after `grow_vocabulary` and before PEFT wrapping (`launch_semantic_sft.py`). Initialized all 67 active signs from stock embeddings of their English glosses: uniform subword mean calibrated to stock input norm (**128.87**) on `embed_tokens`, and head-weighted average `[k, k-1, ..., 1]` calibrated to stock output norm (**0.279**) on `lm_head` (a **462×** norm asymmetry). | Dropped step-1 loss from **5.266 (v0.3) → 3.110 (v0.4)** (**-40.9%**) before a single gradient update, despite growing the active lexicon from 49 to 67 signs. |
| **Rényi Efficiency ($\alpha = 2.5$) Audit** | *Tokenization and the Noiseless Channel* (Zouhar et al., ACL 2023) | Scored candidate vocabularies on the 2,140-document corpus (`renyi_audit.py`) before training to ensure macro additions improved distribution balance rather than creating starved dead rows. | Raised corpus Rényi efficiency ($\alpha=2.5$) from **0.4953** (English BPE) and **0.5698** (v0.3) to **0.5893** (v0.4) while cutting mean tokens/doc from **23.09 → 14.66**. |

Two additional papers informed our architectural boundaries without being folded into v0.4:
- **Over-Tokenized Transformer** (Huang et al., ICML 2025, `arXiv:2501.16975`) shows that input and output vocabularies can be decoupled via sparse hashed n-gram input embeddings for <5% compute overhead—our planned path if High Grug later scales to 2D quadrats (HG-Q) or 10k+ signs without bloating `lm_head`.
- **Prompt/Latent Compression vs. Discrete Protocols** (*Gist Tokens*, Mu et al., `arXiv:2304.08467`; *ICAE*, Ge et al., ICLR 2024, `arXiv:2307.06945`; *500xCompressor*, Li et al., `arXiv:2408.03094`; *Beyond Tokens*, `arXiv:2606.05711`; *Discrete Messages Improve Communication Efficiency among Isolated Intelligent Agents*, OpenReview) clarify why High Grug stays discrete: continuous KV/latent vectors reach extreme ratios (4×–480×) for lossy background context, whereas discrete vocabularies act as auditable, cross-agent bottlenecks where exact obligations and numbers cannot drift.

---

## 3. Results Before and After (Iterative Progression)

Every training run used `openai/gpt-oss-20b` on 2× H200 (Halo 1.3.0, EP2, live sinks) and every evaluation reloaded the checkpoint onto 1× H200 with row-for-row active GPU weight verification on both `embed_tokens` and `lm_head` (ID `0`, ID `200,019`, and ID `205,143`) across seeds `42`, `43`, and `44` (`temperature=0.2`, `top_p=0.9`).

### 3.1 Controlled Iteration Table (Base → v0.1 → v0.2 → v0.3 → v0.4)

| Run | Corpus & Active Signs | Step-1 → Final Loss | Exact ID Transport | Writer Exact | Blind Reader Gold | Exact Reply | Wire Tokens (Orig+Novel 36) | Total Pipeline Tokens | English Probes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stock Base** (`6b133692`, +49-sign dict) | No training (stock `o200k_harmony`) | — | 25/36 (69.4%) | 1/36 (2.8%) | 0/36 (0.0%) | 0/36 (0.0%) | 1,183 | 86,331 (36) | 3/3 |
| **v0.1** (`6b131455` / `6b131852`) | 1,082 rows · 6 templates · 32 signs · 450-tok prompt | 5.931 → 0.0196 | 18/18 | 1/18 (5.6%) | 0/18 (0.0%) | 3/18 (16.7%) | 255 *(18, broken)* | 27,339 *(18)* | — |
| **v0.2** (`6b1324cf` / `6b1327e3`) | 5,466 rows · compositional · 49 signs · no cheat sheet | 5.592 → 0.0310 | 36/36 | 24/36 (66.7%) | 24/36 (66.7%) | 27/36 (75.0%) | 626 | 20,779 (36) | 3/3 |
| **v0.3** (`6b132992` / paired `6b133692`) | 5,949 rows · 49 signs · 393 names · 182 plural units | 5.266 → 0.0161 | **36/36 (100%)** | **36/36 (100%)** | **36/36 (100%)** | **36/36 (100%)** | **636** | **21,528 (36)** | **3/3** |
| **v0.4** (`6b13602f` / `6b13633d`) | 6,565 rows · **67 signs** (+14 macros, +4 SemIDs, asym. init) | **3.110 → 0.0197** | **48/48 (100%)** | **48/48 (100%)** | **48/48 (100%)** | **48/48 (100%)** | **516** *(690 / 48)* | **21,749 (36)** *(28,999 / 48)* | **3/3** |

*Reference message lengths across the 36 original+novel trials: **873** full English tokens, **672** concise English tokens. Across all 48 v0.4 trials: **1,134** full English tokens, **873** concise English tokens, **690** High Grug v0.4 wire tokens (**-39.2%** vs. full English, **-21.0%** vs. concise English).*

### 3.2 Why Each Iteration Improved

- **v0.1 → v0.2 (Template overfitting & missing replies):** v0.1 memorized 6 rigid templates (e.g., `battery` only appeared in `letter`, `count` only used `1..64` and 3 units, poems only had 2 lines, and `reply` training skipped 1-clause `ledger` documents). Rebuilding a compositional generator (1–4 clauses across all 3 genres, single-clause `reply` included) and removing the ~450-token per-turn cheat sheet raised grammar accuracy to **100%** (24/36 exact) and cut total pipeline tokens by **61%**.
- **v0.2 → v0.3 (Open-vocabulary literal copying):** All 12 misses in v0.2 were literal-copying BPE quirks (`" Merit"` leading space, `"Tia-Merit"` split on hyphen in reader JSON, `"amphorae"` → `"amphora"`, `"baskets"` → `"sacks"`). Training over **393 distinct names** (350 hyphenated) and **182 distinct plural units** (including `-ae/-i/-es/-s` and procedural nonce plurals)—while keeping all held-out names, numbers, and units (`Merit`, `Tia`, `Tia-Merit`, `Kemi-Hor`, `Nofret`, `baskets`, `amphorae`, `72`, `405`) strictly excluded—eliminated every literal error (**36/36** exact in a single paired job against stock base’s **0/36**).
- **v0.3 → v0.4 (Density & zero-shot Semantic IDs):** Adding the 14 Super-Glyph macros, 4 Egyptian determinative classifiers, and asymmetric gloss initialization kept **100% accuracy (48/48 canonical)**, added **12/12 zero-shot compositional Semantic-ID generalization** (`oil place`, `gate person`, `bread vessel`, `sun device`), cut initial loss by **40.9%** at step 1, and brought every strict numeric ledger below concise English (e.g., *A granary instruction* `0 sacks`: 19 → **15** vs. 17 concise; *A modern exception*: 10 → **7** vs. 14 concise).

### 3.3 Live Examples (100% Blind Round-Trip in v0.4)

- **Poem (*Song at first light*, 11 wire tokens vs. 16 concise / 21 full English):**  
  `[poem] 𓈍𓇳𓈗 𓄔𓏛𓊡 𓂽𓈗𓂋 [end]`  
  *The sun rises over the river. / The scribe listens to the wind. / The river carries a name.*
- **Strict zero-count ledger (*A granary instruction*, 15 wire tokens vs. 17 concise / 24 full English):**  
  `[ledger] 𓊝𓊛𓋞 𓉖𓏛𓉐 [lit]0[lit-end][lit]sacks[lit-end] [end]`  
  *If the boat does not carry grain, the scribe must record a count of 0 sacks in the storehouse.*
- **Zero-shot Semantic ID (*Sun device alert*, 9 wire tokens vs. 14 concise / 17 full English):**  
  `[ledger] 𓊯[battery]𓍿𓇳 𓂾𓀀𓊁 [end]`  
  *If the battery does not power the sun device, the gate person must send word.*

---

## 4. How to Reproduce

Run from the root of the repository inside the public Halo 1.3.0 Hopper image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`). All commands write outputs to `/tmp` outside the repository tree, require no extra package installs, and disable external logging (`report_to: "none"`).

### v0.3 Paired Base vs. Adapter (Manifest Headline Run)

```sh
# 1. CPU codec, inventory, disjointness, and eval CLI tests
python competition/high-grug/prose/test_prose.py

# 2. Fine-tuning (run.command / finetune.command): 700-step EP2 adapter on 2x H200 (~11 min)
python competition/high-grug/prose/halo_prose.py /tmp/hgs-prose-output --steps 700
python competition/high-grug/prose/halo_prose.py /tmp/hgs-prose-output/checkpoints/checkpoint-700 --verify

# 3. Single-model, single-seed judge evaluation (finetune.eval_command, ~2 min/seed on 1x H200)
# Swap --model between openai/gpt-oss-20b and the trained checkpoint (local path or HF Hub ID) and vary --seed.
python competition/high-grug/prose/evaluate_prose.py \
  --model /tmp/hgs-prose-output/checkpoints/checkpoint-700 \
  --seed 42 --out /tmp/hgs-prose-eval-seed42.json

# 4. Paired 3-seed reproduction (both base and adapter arms in one 1x H200 job, ~19 min)
python competition/high-grug/prose/evaluate_prose.py \
  --adapter /tmp/hgs-prose-output/checkpoints/checkpoint-700 \
  --seeds 42 43 44 --out /tmp/hgs-prose-paired-eval.json
```

### v0.4 Super-Glyph Macros, Semantic IDs & Asymmetric Init

```sh
# 1. CPU tests and Rényi efficiency audit
python competition/high-grug/prose_v4/test_prose_v4.py

# 2. Train 760-step EP2 adapter with asymmetric semantic init on 2x H200 (~12 min)
python competition/high-grug/prose_v4/halo_prose_v4.py /tmp/hgs-v4-out --steps 760

# 3. Single-model, single-seed eval (--model accepts openai/gpt-oss-20b, local path, or HF Hub ID)
python competition/high-grug/prose_v4/evaluate_prose_v4.py \
  --model /tmp/hgs-v4-out/checkpoints/checkpoint-760 \
  --seed 42 --out /tmp/hgs-v4-eval-seed42.json

# 4. 48-trial 3-seed blind evaluation (18 original + 18 novel + 12 zero-shot Semantic IDs) on 1x H200 (~5 min)
python competition/high-grug/prose_v4/evaluate_prose_v4.py \
  --adapter /tmp/hgs-v4-out/checkpoints/checkpoint-760 \
  --out /tmp/hgs-v4-eval48.json --seeds 42 43 44
```

**Why evaluation uses Transformers + PEFT rather than a separate vLLM server:** High Grug expands both untied matrices (`embed_tokens` and `lm_head`) from `201,088` to `205,144` rows inside PEFT `modules_to_save`, requires live GPT-OSS attention sinks (`attn_implementation="eager"`), asserts active GPU weight equality row-by-row against `adapter_model.safetensors`, and splices untouched raw integer token-ID arrays directly into the receiver’s `input_ids` tensor without text re-encoding. Each single-seed evaluation completes in ~2 minutes on 1× H200 (well under the 2-hour per-seed limit) using only packages preinstalled in the Halo 1.3.0 image.

---

## 5. Third-Party Materials and Versions

- **Base model:** `openai/gpt-oss-20b`, revision `6cee5e81ee83917806bbde320786a8fb61efebee` (Hugging Face Hub, Apache-2.0).
- **Training framework & image:** White Circle Halo `v1.3.0`, container `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, competition base commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.
- **Character standard:** Unicode Character Database `16.0.0` (Egyptian Hieroglyphs `U+13000–1342F`, Extended-A `U+13460–143FA`, Format Controls `U+13430–13455`; Unicode License v3).
- **Display font (overview demo only):** Noto Sans Egyptian Hieroglyphs (SIL Open Font License 1.1).
- **Datasets:** Synthetic compositional corpora generated deterministically in-repo by `competition/high-grug/prose/corpus.py` (v0.3, 5,949 rows) and `competition/high-grug/prose_v4/corpus_v4.py` (v0.4, 6,565 rows) with automated held-out disjointness tests (`generated_with: []`, no third-party training datasets or external LLM labelers), published openly at [toasterson/high-grug-prose-corpus](https://huggingface.co/datasets/toasterson/high-grug-prose-corpus).

---

## 6. Platforms Used

- **Hugging Face Jobs (prepaid competition credits):** Executed all GPU training and evaluation jobs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (total prose pipeline compute: **2.011 H200 GPU-hours** across 10 jobs; exact billed spend recorded on the participant’s Hugging Face Jobs account):
  - `h200x2` (2× NVIDIA H200 — **2,568s / 0.713 node-hours / 1.427 GPU-hours**): v0.1 preflight (`166s`) and 256-step run (`355s`), v0.2 640-step run (`667s`), v0.3 700-step run (`640s`), v0.4 760-step run (`740s`). Calling code: `competition/high-grug/prose/halo_prose.py` and `competition/high-grug/prose_v4/halo_prose_v4.py`.
  - `h200` (1× NVIDIA H200 — **2,104s / 0.584 GPU-hours**): v0.1 eval (`151s`), v0.2 eval (`256s`), v0.3 eval (`292s`), v0.3 paired base+adapter eval (`1,113s`), v0.4 48-trial eval (`292s`). Calling code: `competition/high-grug/prose/evaluate_prose.py` and `competition/high-grug/prose_v4/evaluate_prose_v4.py`.
  - Private Hugging Face bucket (`toasterson/halo-runs`) for intermediate checkpoints and eval JSONs.
- **Local Linux workstation (CPU only):** Tokenizer verification, deterministic codec and corpus disjointness unit tests (`test_prose.py`, `test_prose_v4.py`), Rényi efficiency audit (`renyi_audit.py`), independent verification of every downloaded evaluation JSON, and interactive HTML overview rendering.
- **GitHub:** Private development repository (`Toasterson/halo-private`, branch `high-grug`) with the `halo-competition` GitHub App installed; public submission fork (`Toasterson/halo`, branch `high-grug`).
- **Hugging Face Hub & Spaces:** Public model repository ([toasterson/high-grug-gpt-oss-20b-v0.3](https://huggingface.co/toasterson/high-grug-gpt-oss-20b-v0.3)), public dataset repository ([toasterson/high-grug-prose-corpus](https://huggingface.co/datasets/toasterson/high-grug-prose-corpus)), and public Static Space hosting this writeup ([toasterson/high-grug-halo-writeup](https://huggingface.co/spaces/toasterson/high-grug-halo-writeup)).
- **Partner best-use tracks entered:** None (`partner_tracks: []`).

---

## 7. Limitations

- **Active vs. reserved signs:** All 5,125 signs occupy 1-to-1 token IDs in both `embed_tokens` and `lm_head`, while **49 signs** (v0.3) and **67 signs** (v0.4) are actively trained. Scaling meanings to the remaining ~5,058 reserved signs, full paper quantifiers/modalities, and 2D quadrat layout (HG-Q) remains future work.
- **Domain scope:** Training and evaluation cover structured poems, ledgers, letters, modern equipment rules, and compositional Semantic IDs rather than unrestricted free-form natural-language prose.
- **General-capability regression coverage:** Training retains all stock `o200k_harmony` token IDs (`0–200,018`) untouched and mixes in ordinary English retention rows; local regression checks passed **3/3** English math/knowledge probes with **0** leaked glyphs, while broad instruction-following and tool-use benchmarks have not yet been run locally.
- **Paired baseline coverage:** The same-job paired base-vs.-adapter evaluation covers v0.3’s 36-trial suite (`paired-eval-36-trials.json`); v0.4’s 48-trial evaluation (`v4-eval-48-trials.json`) ran the adapter arm on the identical 36 trials plus 12 zero-shot Semantic-ID trials (`evaluate_prose_v4.py --with-base` and `--model openai/gpt-oss-20b` now support paired base scoring on v0.4 as well).

---

## 8. References

1. **SuperBPE:** A. Liu et al., *"SuperBPE: Space Travel for Language Models"*, 2025. [arXiv:2503.13423](https://arxiv.org/abs/2503.13423)
2. **BoundlessBPE:** C. W. Schmidt et al., *"Boundless Byte Pair Encoding: Breaking the Pre-tokenization Barrier"*, COLM 2025. [arXiv:2504.00178](https://arxiv.org/abs/2504.00178)
3. **Fast Vocabulary Transfer (FVT):** L. Gee et al., *"Fast Vocabulary Transfer for Language Model Compression"*, EMNLP 2022. [arXiv:2402.09977](https://arxiv.org/abs/2402.09977)
4. **FOCUS:** K. Dobler & G. de Melo, *"FOCUS: Effective Embedding Initialization for Monolingual Specialization of Multilingual Models"*, EMNLP 2023. [arXiv:2305.14481](https://arxiv.org/abs/2305.14481)
5. **ZeTT:** B. Minixhofer, E. M. Ponti, & I. Vulić, *"Zero-Shot Tokenizer Transfer"*, 2024. [arXiv:2405.07883](https://arxiv.org/abs/2405.07883)
6. **Input–Output Asymmetry in Vocabulary Extension:** *"Beyond Initialization Loss: A Systematic Study of Token Embedding Initialization Strategies for LLM Vocabulary Extension"*, 2026. [arXiv:2608.03494](https://arxiv.org/abs/2608.03494)
7. **TIGER / Semantic IDs:** S. Rajput et al., *"Recommender Systems with Generative Retrieval"*, NeurIPS 2023. [arXiv:2305.05065](https://arxiv.org/abs/2305.05065)
8. **Rényi Tokenization Efficiency:** V. Zouhar, C. Meister, J. L. Gastaldi, L. Du, M. Sachan, & R. Cotterell, *"Tokenization and the Noiseless Channel"*, ACL 2023. [arXiv:2306.16842](https://arxiv.org/abs/2306.16842)
9. **Over-Tokenized Transformer:** H. Huang et al. (ByteDance Seed), *"Over-Tokenized Transformer: Vocabulary is Generally Worth Scaling"*, ICML 2025. [arXiv:2501.16975](https://arxiv.org/abs/2501.16975)
10. **Context Compression & Multi-Agent Protocols:** J. Mu et al., *"Learning to Compress Prompts with Gist Tokens"*, 2023 ([arXiv:2304.08467](https://arxiv.org/abs/2304.08467)); T. Ge et al., *"In-Context Autoencoder for Context Compression in a Large Language Model"*, ICLR 2024 ([arXiv:2307.06945](https://arxiv.org/abs/2307.06945)); Z. Li et al., *"500xCompressor: Generalized Prompt Compression for Large Language Models"*, ACL ([arXiv:2408.03094](https://arxiv.org/abs/2408.03094)); *"Beyond Tokens: A Unified Framework for Latent Communication in LLM-Based Multi-Agent Systems"*, 2026 ([arXiv:2606.05711](https://arxiv.org/abs/2606.05711)).
