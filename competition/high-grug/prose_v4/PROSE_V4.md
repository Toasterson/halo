# High Grug v0.4 — Super-Glyph Macros, Egyptian Semantic IDs & Asymmetric Semantic Initialization

High Grug v0.4 applies four tokenization and vocabulary-adaptation techniques inside the exact same pinned 5,125-sign, 205,144-row GPT-OSS-20B tokenizer allocation (`competition/high-grug/prose/glyphs.json`):

1. **Super-Glyph Macros (SuperBPE / BoundlessBPE):** 14 lossless compositional macro hieroglyphs (`if-not`, `if-not-carry`, `if-not-powers`, `must-store`, `must-store-count`, `must-send-word`, `forbid-before`, `forbid-dispatch-before`, `must-carry`, `must-open`, `must-guard`, `must-give`, `metaphor-carry`, `metaphor-speaks`) contract frequent operator chains on the wire and deterministically expand back to atomic ASTs.
2. **Hierarchical Factored Semantic IDs (TIGER / RQ-VAE + Egyptian Determinatives):** 4 Egyptian determinative classifiers (`𓊖` `cls-place`, `𓀀` `cls-person`, `𓎸` `cls-vessel`, `𓍿` `cls-device`) compose with roots into 2-token structured concepts (`𓊖𓏌` oil place, `𓀀𓊁` gate person, `𓎸𓏏` bread vessel, `𓍿𓇳` sun device).
3. **Rényi Efficiency ($\alpha = 2.5$) Audit (Zouhar et al., ACL 2023):** `renyi_audit.py` verifies that v0.4 raises corpus Rényi efficiency from `0.4953` (English BPE) and `0.5698` (v0.3) to `0.5893` while lowering mean tokens/doc from `23.09` to `14.66`.
4. **Asymmetric Semantic Gloss Initialization (FVT / FOCUS / Input–Output Asymmetry):** `launch_semantic_sft.py` hooks Halo 1.3.0 right after `grow_vocabulary` to initialize all 67 active signs from stock GPT-OSS embeddings of their English glosses—uniform subword mean calibrated to stock input norm (`128.87`) on `embed_tokens`, and head-weighted subword average calibrated to stock output norm (`0.279`) on `lm_head`. Step-1 loss dropped from `5.266` (v0.3) to `3.110` (-40.9%) before the first gradient step.

## Measured Results (48 Blind Raw-Token Handoffs, Seeds 42–44)

- **All 48 trials (18 original + 18 novel + 12 zero-shot Semantic IDs):** **48/48 (100%)** exact raw ID transport, **48/48** canonical writer packets, **48/48** exact blind reader gold recoveries, **48/48** exact glyph replies; **690** wire tokens vs. **873** concise English (-21.0%) and **1,134** full English (-39.2%).
- **Exact 36-trial comparison vs. v0.3 (`orig_plus_novel_36`):** **36/36** exact in **516** wire tokens vs. **636** in v0.3 (-18.9%), **672** concise English (-23.2%), **873** full English (-40.9%), and **1,183** stock base.
- **Zero-shot Semantic ID suite (`semantic_id_12`):** **12/12 (100%)** exact blind handoffs on 4 unseen `(classifier, root)` pairings (`oil place`, `gate person`, `bread vessel`, `sun device`) and unseen name `Tura-Nofret`.
- **Ordinary English regression probes:** **3/3 (100%)** passed with 0 leaked glyphs.

## Reproduce

Run from the repository root inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (zero extra installs):

```sh
python competition/high-grug/prose_v4/test_prose_v4.py
python competition/high-grug/prose_v4/halo_prose_v4.py /tmp/hgs-v4-out --steps 760

# Judge single-model, single-seed CLI (--model accepts openai/gpt-oss-20b, local checkpoint, or HF Hub repo ID)
python competition/high-grug/prose_v4/evaluate_prose_v4.py \
  --model /tmp/hgs-v4-out/checkpoints/checkpoint-760 \
  --seed 42 --out /tmp/hgs-v4-eval-seed42.json

# Full 48-trial 3-seed evaluation (add --with-base to include stock openai/gpt-oss-20b with full 67-sign dictionary)
python competition/high-grug/prose_v4/evaluate_prose_v4.py \
  --adapter /tmp/hgs-v4-out/checkpoints/checkpoint-760 \
  --out /tmp/hgs-v4-eval48.json --seeds 42 43 44
```

Evaluation runs via Transformers + PEFT in the Halo 1.3.0 image (~2 min/seed on 1× H200) rather than a separate vLLM server so the 205,144-row untied `embed_tokens`/`lm_head` `modules_to_save`, live GPT-OSS attention sinks, row-level active GPU weight checks, and raw integer `input_ids` splicing are verified directly.
