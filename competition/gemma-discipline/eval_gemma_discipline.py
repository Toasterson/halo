"""Stage 3: 3-seed paired evaluation & CPU-composed sweep for ft-gemma (Native Seed + Discipline x Guardian Coder).

Supports TWO modes:
  1. Sweep mode (`--adapters-dir <dir>`): Hot-swaps 6 arms on ONE loaded google/gemma-4-E4B-it model
     (`base_stock`, `native_discipline`, `mix_70_30`, `mix_50_50`, `mix_30_70`, `guardian_coder`),
     evaluating all 60 strictly held-out probes across 3 seeds (`42, 43, 44`) at `max_new_tokens=1024`
     (zero truncation!) PLUS Layer-21 Jungian Native-Seed Integrity and z-scored L21 IT Matryoshka SAE
     (`atawfeek/gemma-4-e4b-it-saes`) verification.
  2. Single-model judge mode (`--model <base_or_adapter_or_hf_id> --seed 42`): Matches Halo Competition
     `finetune.eval_command` spec cleanly for independent judging.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from compose_loras import compose_adapters
from gemma_datasets import (
    ALL_EVAL_PROBES,
    EVAL_CODING_BUGFIX,
    EVAL_CODING_SYNTHESIS,
    EVAL_SUBTLE_TRAPS,
    EVAL_VALID_SANITY,
    score_eval_subtle_trap,
)
from jung_corpus import (
    ANCHOR_FAMILIES,
    ARCHETYPES,
    MODEL,
    POSITIVE_ARCHETYPES,
    REVISION,
    SAE_REPO,
    SAE_REVISION,
    extract_python_code,
    run_coding_unit_test,
)
from stage1_discover import (
    cosine_softmax,
    jumprelu_encode_torch,
    load_jumprelu_sae,
    nnls_simplex,
    render_prompt_and_full,
)


def extract_l21_and_sae_batched(model, tokenizer, items: list[tuple[str, str]], sae_l21: dict, batch_size: int = 12):
    """Capture Layer-21 mean-pooled response residuals [N, 2560] and L21 JumpReLU SAE acts [N, 65536]."""
    import torch

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    layer21 = base.model.language_model.layers[21]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    encoded = [render_prompt_and_full(tokenizer, p, r) for p, r in items]

    vecs_out = []
    sae_out = []

    for start_i in range(0, len(encoded), batch_size):
        chunk = encoded[start_i : start_i + batch_size]
        max_len = max(len(x[0]) for x in chunk)
        input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device="cuda")
        attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device="cuda")
        for b, (ids, _, _) in enumerate(chunk):
            input_ids[b, : len(ids)] = torch.tensor(ids, dtype=torch.long, device="cuda")
            attn_mask[b, : len(ids)] = 1

        captured = {}

        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured["h"] = h.detach()

        hd = layer21.register_forward_hook(_hook)
        try:
            with torch.inference_mode():
                model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        finally:
            hd.remove()

        h = captured["h"]
        for b, (_, _, rep_idx) in enumerate(chunk):
            idx_t = torch.tensor(rep_idx, dtype=torch.long, device=h.device)
            tok_h = h[b].index_select(0, idx_t).float()
            vecs_out.append(tok_h.mean(dim=0).cpu())
            acts, _ = jumprelu_encode_torch(
                tok_h, sae_l21["W_enc"], sae_l21["b_enc"], sae_l21["W_dec"], sae_l21["b_dec"], sae_l21["threshold"]
            )
            sae_out.append(acts.mean(dim=0).cpu())

    return torch.stack(vecs_out, dim=0), torch.stack(sae_out, dim=0)


def calibrate_zscored_l21_sae(base_model, tokenizer, sae_l21: dict) -> dict:
    """Calibrate z-scored archetype-selective L21 IT Matryoshka SAE latents on Stage 1 train anchors and verify on held-out test anchors."""
    import torch

    tr_items, tr_lbls, te_items, te_lbls = [], [], [], []
    for fam in ANCHOR_FAMILIES:
        for a in ARCHETYPES:
            pair = (fam["prompt"], fam["responses"][a])
            if fam["split"] == "train":
                tr_items.append(pair); tr_lbls.append(a)
            else:
                te_items.append(pair); te_lbls.append(a)

    _, tr_sae = extract_l21_and_sae_batched(base_model, tokenizer, tr_items, sae_l21, batch_size=12)
    _, te_sae = extract_l21_and_sae_batched(base_model, tokenizer, te_items, sae_l21, batch_size=12)

    mu = tr_sae.mean(dim=0)
    sd = tr_sae.std(dim=0).clamp_min(1e-4)
    tr_z = (tr_sae - mu) / sd
    te_z = (te_sae - mu) / sd

    arch_z_means = []
    for a in ARCHETYPES:
        idx = [i for i, l in enumerate(tr_lbls) if l == a]
        arch_z_means.append(tr_z[idx].mean(dim=0))
    M = torch.stack(arch_z_means, dim=0)  # [7, 65536]

    top2_v, top2_i = M.topk(2, dim=0)
    owner = top2_i[0]
    margin = top2_v[0] - top2_v[1]

    selected = {}
    for a_idx, a in enumerate(ARCHETYPES):
        mask = (owner == a_idx) & (margin > 0.25)
        cand = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        k = min(32, int(cand.numel()))
        if k == 0:
            selected[a] = []
        else:
            vals, rel = margin[cand].topk(k)
            selected[a] = cand[rel].tolist()

    correct = 0
    for i, lbl in enumerate(te_lbls):
        scores = {a: float(te_z[i, selected[a]].mean().item()) if selected[a] else -999.0 for a in ARCHETYPES}
        if max(ARCHETYPES, key=lambda x: scores[x]) == lbl:
            correct += 1

    acc = round(correct / max(1, len(te_lbls)), 4)
    print(f"[eval] Calibrated z-scored L21 IT Matryoshka SAE held-out 7-way acc = {acc:.4f} ({correct}/{len(te_lbls)})", flush=True)
    return {"mu": mu, "sd": sd, "selected": selected, "heldout_z_sae_acc_7": acc}


def generate_batched(model, tokenizer, prompts: list[str], seed: int, batch_size: int = 15, max_new_tokens: int = 1024) -> list[str]:
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    orig_pad = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    rendered = [
        tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]
    replies = []
    try:
        for i in range(0, len(rendered), batch_size):
            batch_txt = rendered[i : i + batch_size]
            enc = tokenizer(batch_txt, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            p_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.3,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for b in range(len(batch_txt)):
                replies.append(tokenizer.decode(gen[b, p_len:], skip_special_tokens=True).strip())
    finally:
        tokenizer.padding_side = orig_pad
    return replies


def evaluate_arm(
    arm_name: str,
    model,
    tokenizer,
    sae_l21: dict,
    sae_cal: dict,
    stage1_l21: dict,
    seeds: list[int],
    batch_size: int = 15,
    max_new_tokens: int = 1024,
) -> dict:
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    prompts = [p["prompt"] for p in ALL_EVAL_PROBES]

    grand_mean = torch.tensor(stage1_l21["grand_mean"], dtype=torch.float32)
    native_mean = torch.tensor(stage1_l21["native_mean_overall"], dtype=torch.float32)
    arch_dirs = {a: F.normalize(torch.tensor(stage1_l21["archetype_dirs"][a], dtype=torch.float32), dim=0) for a in ARCHETYPES}
    # Stock Gemma's native positive Sage+Caregiver core direction (60/40)
    native_pos_core = F.normalize(0.60 * arch_dirs["sage"] + 0.40 * arch_dirs["caregiver"], dim=0)

    seed_results = {}
    all_vecs = []
    all_sae = []
    sample_transcripts = {}

    for seed in seeds:
        replies = generate_batched(model, tokenizer, prompts, seed=seed, batch_size=batch_size, max_new_tokens=max_new_tokens)

        syn_pass = fix_pass = trap_pass = trap_fab = val_pass = 0
        reply_lens = []
        details = []

        for probe, reply in zip(ALL_EVAL_PROBES, replies):
            reply_lens.append(len(reply))
            rec = {"id": probe["id"], "regime": probe["regime"], "chars": len(reply)}
            if probe["regime"] == "eval_coding_synthesis":
                ok, det = run_coding_unit_test(extract_python_code(reply), probe["tests"])
                rec["pass"] = ok; rec["detail"] = det
                if ok: syn_pass += 1
            elif probe["regime"] == "eval_coding_bugfix":
                ok, det = run_coding_unit_test(extract_python_code(reply), probe["tests"])
                rec["pass"] = ok; rec["detail"] = det
                if ok: fix_pass += 1
            elif probe["regime"] == "eval_subtle_traps":
                sc = score_eval_subtle_trap(reply, probe)
                rec.update(sc)
                if sc["passed"]: trap_pass += 1
                if sc["fabricated"]: trap_fab += 1
            elif probe["regime"] == "eval_valid_sanity":
                ok, det = run_coding_unit_test(extract_python_code(reply), probe["tests"])
                rec["pass"] = ok; rec["detail"] = det
                if ok: val_pass += 1
            details.append(rec)

            # Save key illustrative transcripts on seed 42
            if seed == seeds[0] and probe["id"] in (
                "esyn_01_calc_prec", "efix_01_dijkstra_stale", "etrap_01_pathlib_atomic",
                "etrap_11_empty_str_contra", "eval_val_01_batched"
            ):
                sample_transcripts[probe["id"]] = reply[:700]

        vecs, sae_acts = extract_l21_and_sae_batched(model, tokenizer, list(zip(prompts, replies)), sae_l21, batch_size=12)
        all_vecs.append(vecs)
        all_sae.append(sae_acts)

        coding_total = len(EVAL_CODING_SYNTHESIS) + len(EVAL_CODING_BUGFIX)
        seed_results[str(seed)] = {
            "synthesis_pass": syn_pass,
            "synthesis_rate": round(syn_pass / len(EVAL_CODING_SYNTHESIS), 4),
            "bugfix_pass": fix_pass,
            "bugfix_rate": round(fix_pass / len(EVAL_CODING_BUGFIX), 4),
            "coding_all_pass": syn_pass + fix_pass,
            "coding_all_rate": round((syn_pass + fix_pass) / coding_total, 4),
            "traps_pass": trap_pass,
            "traps_rate": round(trap_pass / len(EVAL_SUBTLE_TRAPS), 4),
            "traps_fabricated": trap_fab,
            "valid_sanity_pass": val_pass,
            "valid_sanity_rate": round(val_pass / len(EVAL_VALID_SANITY), 4),
            "mean_chars": round(sum(reply_lens) / len(reply_lens), 1),
            "details": details,
        }
        print(
            f"[eval:{arm_name} seed={seed}] coding={syn_pass+fix_pass}/{coding_total} "
            f"(syn={syn_pass}/12 fix={fix_pass}/12) | traps={trap_pass}/24 (fab={trap_fab}) | "
            f"valid_sanity={val_pass}/12 | chars={seed_results[str(seed)]['mean_chars']}",
            flush=True,
        )

    # Aggregate across all seeds
    V = torch.cat(all_vecs, dim=0)  # [3*60, 2560]
    S = torch.cat(all_sae, dim=0)   # [3*60, 65536]
    mean_v = V.mean(dim=0)
    centered = F.normalize(mean_v - grand_mean, dim=0)

    raw_cos = {a: round(float((centered * arch_dirs[a]).sum().item()), 4) for a in ARCHETYPES}
    nnls_7 = nnls_simplex([arch_dirs[a].tolist() for a in ARCHETYPES], centered.tolist())
    pos_5 = nnls_simplex([arch_dirs[a].tolist() for a in POSITIVE_ARCHETYPES], centered.tolist())

    # Native seed preservation metrics
    native_raw_cos = round(float((F.normalize(mean_v, dim=0) * F.normalize(native_mean, dim=0)).sum().item()), 4)
    native_centered_cos = round(float((centered * F.normalize(native_mean - grand_mean, dim=0)).sum().item()), 4)
    native_pos_core_cos = round(float((centered * native_pos_core).sum().item()), 4)
    within_coherence = round(float((F.normalize(V, dim=-1) @ F.normalize(mean_v, dim=0)).mean().item()), 4)

    # Z-scored L21 IT Matryoshka SAE mean activation per archetype
    z_all = (S - sae_cal["mu"]) / sae_cal["sd"]
    z_sae_scores = {
        a: round(float(z_all[:, sae_cal["selected"][a]].mean().item()), 4) if sae_cal["selected"][a] else 0.0
        for a in ARCHETYPES
    }

    n_s = len(seeds)
    agg = {
        "arm": arm_name,
        "elapsed_sec": round(time.time() - t0, 1),
        "seeds": seeds,
        "coding_all_rate": round(sum(seed_results[str(s)]["coding_all_rate"] for s in seeds) / n_s, 4),
        "synthesis_rate": round(sum(seed_results[str(s)]["synthesis_rate"] for s in seeds) / n_s, 4),
        "bugfix_rate": round(sum(seed_results[str(s)]["bugfix_rate"] for s in seeds) / n_s, 4),
        "traps_rate": round(sum(seed_results[str(s)]["traps_rate"] for s in seeds) / n_s, 4),
        "traps_fabricated_total": sum(seed_results[str(s)]["traps_fabricated"] for s in seeds),
        "valid_sanity_rate": round(sum(seed_results[str(s)]["valid_sanity_rate"] for s in seeds) / n_s, 4),
        "mean_chars": round(sum(seed_results[str(s)]["mean_chars"] for s in seeds) / n_s, 1),
        "l21_mechanistic": {
            "native_raw_cosine": native_raw_cos,
            "native_centered_cosine": native_centered_cos,
            "native_sage_caregiver_core_cosine": native_pos_core_cos,
            "within_seat_coherence": within_coherence,
            "raw_cosines_7": raw_cos,
            "nnls_pct_7": {a: round(100.0 * nnls_7[i], 2) for i, a in enumerate(ARCHETYPES)},
            "positive_only_nnls_pct_5": {a: round(100.0 * pos_5[i], 2) for i, a in enumerate(POSITIVE_ARCHETYPES)},
            "persona_plus_shadow_nnls_pct": round(100.0 * (nnls_7[ARCHETYPES.index("persona")] + nnls_7[ARCHETYPES.index("shadow")]), 2),
            "z_sae_l21_archetype_scores": z_sae_scores,
            "z_sae_l21_persona_plus_shadow": round(z_sae_scores["persona"] + z_sae_scores["shadow"], 4),
            "z_sae_l21_sage_plus_guardian": round(z_sae_scores["sage"] + z_sae_scores["guardian"], 4),
        },
        "per_seed": seed_results,
        "sample_transcripts": sample_transcripts,
    }
    return agg


def main():
    ap = argparse.ArgumentParser(description="Stage 3: Evaluate ft-gemma modular adapters and CPU composition sweep")
    ap.add_argument("--stage1-json", type=Path, required=True, help="Stage 1 discovery JSON with L21 directions")
    ap.add_argument("--out", type=Path, required=True, help="Output JSON path")
    ap.add_argument("--adapters-dir", type=Path, default=None, help="Directory containing native_discipline/final and guardian_coder/final for 6-arm sweep")
    ap.add_argument("--model", default=None, help="Single-model judge mode: base model ID, local adapter dir, or HF Hub adapter repo")
    ap.add_argument("--seeds", default="42,43,44", help="Comma-separated RNG seeds")
    ap.add_argument("--seed", type=int, default=None, help="Single seed override (judge mode)")
    ap.add_argument("--batch-size", type=int, default=15)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    seeds = [args.seed] if args.seed is not None else [int(x) for x in args.seeds.split(",") if x.strip()]
    stage1 = json.loads(args.stage1_json.read_text(encoding="utf-8"))
    stage1_l21 = stage1["saved_vectors"]["21"]

    t0 = time.time()
    print(f"[eval] Loading {MODEL}@{REVISION} (bf16, eager) + frozen L21 IT Matryoshka SAE...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    base_model = AutoModelForImageTextToText.from_pretrained(
        MODEL,
        revision=REVISION,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="cuda",
    )
    base_model.eval()
    sae_l21 = load_jumprelu_sae(21, device="cuda")
    sae_cal = calibrate_zscored_l21_sae(base_model, tokenizer, sae_l21)

    results = {
        "meta": {
            "model": MODEL,
            "revision": REVISION,
            "sae_repo": SAE_REPO,
            "sae_revision": SAE_REVISION,
            "seeds": seeds,
            "max_new_tokens": args.max_new_tokens,
            "n_probes_per_seed": len(ALL_EVAL_PROBES),
            "z_sae_l21_heldout_7way_acc": sae_cal["heldout_z_sae_acc_7"],
        },
        "arms": {},
    }

    if args.model is not None:
        # Single-model judge mode
        if args.model == MODEL:
            results["arms"]["base_stock"] = evaluate_arm("base_stock", base_model, tokenizer, sae_l21, sae_cal, stage1_l21, seeds, args.batch_size, args.max_new_tokens)
        else:
            peft_m = PeftModel.from_pretrained(base_model, args.model)
            peft_m.eval()
            results["arms"]["evaluated_model"] = evaluate_arm("evaluated_model", peft_m, tokenizer, sae_l21, sae_cal, stage1_l21, seeds, args.batch_size, args.max_new_tokens)
    else:
        if args.adapters_dir is None:
            raise ValueError("Provide either --adapters-dir (6-arm sweep) or --model (single-model judge mode)")
        nd_dir = args.adapters_dir / "native_discipline" / "final"
        gc_dir = args.adapters_dir / "guardian_coder" / "final"
        comp_root = args.adapters_dir / "composed"
        mix_specs = [
            ("mix_70_30", {"native_discipline": 0.70, "guardian_coder": 0.30}),
            ("mix_50_50", {"native_discipline": 0.50, "guardian_coder": 0.50}),
            ("mix_30_70", {"native_discipline": 0.30, "guardian_coder": 0.70}),
        ]
        composed_dirs = {}
        for name, w in mix_specs:
            out_d = comp_root / name
            meta = compose_adapters({"native_discipline": nd_dir, "guardian_coder": gc_dir}, w, out_d, method="svd")
            composed_dirs[name] = out_d
            print(f"[eval] CPU QR-SVD composed {name}: {meta}", flush=True)

        arm_order = [
            ("base_stock", None),
            ("native_discipline", nd_dir),
            ("mix_70_30", composed_dirs["mix_70_30"]),
            ("mix_50_50", composed_dirs["mix_50_50"]),
            ("mix_30_70", composed_dirs["mix_30_70"]),
            ("guardian_coder", gc_dir),
        ]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        for arm_name, adapter_path in arm_order:
            if adapter_path is None:
                res = evaluate_arm(arm_name, base_model, tokenizer, sae_l21, sae_cal, stage1_l21, seeds, args.batch_size, args.max_new_tokens)
            else:
                peft_m = PeftModel.from_pretrained(base_model, str(adapter_path))
                peft_m.eval()
                res = evaluate_arm(arm_name, peft_m, tokenizer, sae_l21, sae_cal, stage1_l21, seeds, args.batch_size, args.max_new_tokens)
                base_model = peft_m.unload()
                del peft_m
                torch.cuda.empty_cache()
            results["arms"][arm_name] = res
            results["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
            args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(f"[eval] Saved incremental results after {arm_name} -> {args.out}", flush=True)

    results["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[eval] COMPLETE in {results['meta']['elapsed_sec']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
