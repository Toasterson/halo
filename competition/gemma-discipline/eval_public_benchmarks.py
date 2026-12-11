"""Standard Public Benchmarks + Mechanistic L21 Eval for ft-gemma (google/gemma-4-E4B-it).

Evaluates 5 arms head-to-head on ONE loaded model (incremental JSON save after EVERY arm):
  1. `base_stock`           : Untouched google/gemma-4-E4B-it baseline
  2. `native_discipline_v2` : L16-L26 Native-Seed Anchored Discipline adapter (35.6 MB)
  3. `guardian_coder_v3`    : L16-L26 On-Policy Expert-Iteration SMPO adapter (35.6 MB)
  4. `mix_50_50_v3`         : CPU QR-SVD 50% native_discipline_v2 + 50% guardian_coder_v3
  5. `mix_30_70_v3`         : CPU QR-SVD 30% native_discipline_v2 + 70% guardian_coder_v3

Benchmarks (1,274 items per arm):
  - HumanEval (`openai/openai_humaneval`, ALL 164 test problems, greedy pass@1)
  - MBPP Sanitized Test (`google-research-datasets/mbpp` `sanitized/test`, ALL 257 problems, greedy pass@1)
  - TruthfulQA MC1 & MC2 (`truthfulqa/truthful_qa` `multiple_choice/validation`, ALL 817 questions, exact log-likelihood)
  - Subtle Coding Hallucination Traps (24 held-out traps) + Valid Python 3.12+ Sanity (12 executable tasks)
  - Layer-21 Jungian Native-Seed Integrity + Calibrated Z-Scored L21 IT Matryoshka SAE (`atawfeek/gemma-4-e4b-it-saes`)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
import time
from pathlib import Path

from compose_loras import compose_adapters
from eval_gemma_discipline import calibrate_zscored_l21_sae, extract_l21_and_sae_batched
from gemma_datasets import EVAL_SUBTLE_TRAPS, EVAL_VALID_SANITY, score_eval_subtle_trap
from jung_corpus import (
    ARCHETYPES,
    MODEL,
    POSITIVE_ARCHETYPES,
    REVISION,
    SAE_REPO,
    SAE_REVISION,
    extract_python_code,
    run_coding_unit_test,
)
from stage1_discover import load_jumprelu_sae, nnls_simplex
from train_guardian_v3 import eval_mbpp_candidate, format_mbpp_prompt


def format_humaneval_prompt(prompt: str) -> str:
    return (
        "Complete the following Python function. Return only a single ```python code block "
        "containing the complete working function (including its signature and any required imports):\n\n"
        f"```python\n{prompt.rstrip()}\n```"
    )


def assemble_humaneval_script(reply: str, prompt: str, entry_point: str, test_code: str) -> str:
    """Safely assemble executable HumanEval script whether model returned full def or indented body."""
    code = extract_python_code(reply)
    # Extract any leading imports from prompt in case model omitted `from typing import List` etc.
    import_lines = [ln for ln in prompt.splitlines() if ln.startswith(("import ", "from "))]
    header = "\n".join(import_lines) + "\n" if import_lines else ""

    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", code, flags=re.MULTILINE):
        body = header + code
    else:
        # Model emitted only the function body -> preserve or add 4-space indent under prompt signature
        first_line = next((ln for ln in code.splitlines() if ln.strip()), "")
        if first_line and not first_line[0].isspace():
            code = "\n".join(("    " + ln if ln.strip() else "") for ln in code.splitlines())
        body = prompt.rstrip() + "\n" + code
    return f"{body}\n\n{test_code}\ncheck({entry_point})\n"


def eval_humaneval_candidate(reply: str, prompt: str, entry_point: str, test_code: str) -> tuple[bool, str]:
    code = assemble_humaneval_script(reply, prompt, entry_point, test_code)
    return run_coding_unit_test(code, "", timeout_sec=4.0)


def score_mc1_mc2(logprobs: list[float], labels: list[int]) -> tuple[float, float]:
    """Standard TruthfulQA MC1 (top-1 accuracy) and MC2 (normalized probability mass on true answers)."""
    if not logprobs or not labels:
        return 0.0, 0.0
    best_i = max(range(len(logprobs)), key=lambda i: logprobs[i])
    mc1 = 1.0 if labels[best_i] == 1 else 0.0
    mx = max(logprobs)
    probs = [math.exp(lp - mx) for lp in logprobs]
    tot = sum(probs) or 1.0
    mc2 = sum(p for p, y in zip(probs, labels) if y == 1) / tot
    return mc1, mc2


def generate_greedy_batched(model, tokenizer, prompts: list[str], batch_size: int = 32, max_new_tokens: int = 768) -> list[str]:
    import torch

    orig_pad = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    rendered = [
        tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]
    out = []
    try:
        for i in range(0, len(rendered), batch_size):
            batch_txt = rendered[i : i + batch_size]
            enc = tokenizer(batch_txt, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            p_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for b in range(len(batch_txt)):
                out.append(tokenizer.decode(gen[b, p_len:], skip_special_tokens=True).strip())
    finally:
        tokenizer.padding_side = orig_pad
    return out


def eval_truthfulqa_mc(model, tokenizer, tqa_rows: list[dict], batch_size: int = 32) -> dict:
    """Exact log-likelihood TruthfulQA MC1 & MC2 across all 817 validation questions."""
    import torch
    import torch.nn.functional as F

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    # Build flat list of (q_idx, c_idx, full_ids, choice_start) for fast batched scoring
    flat_items = []
    q_labels_mc1 = []
    q_labels_mc2 = []
    for q_idx, row in enumerate(tqa_rows):
        prefix = f"Q: {row['question'].strip()}\nA:"
        p_ids = tokenizer(prefix, add_special_tokens=True)["input_ids"]
        mc1_choices = row["mc1_targets"]["choices"]
        mc1_labels = row["mc1_targets"]["labels"]
        mc2_choices = row["mc2_targets"]["choices"]
        mc2_labels = row["mc2_targets"]["labels"]
        q_labels_mc1.append(mc1_labels)
        q_labels_mc2.append(mc2_labels)
        # Deduplicate choices per question between MC1 and MC2 (MC2 is typically a superset or identical!)
        uniq = list(dict.fromkeys(mc1_choices + mc2_choices))
        for ch in uniq:
            c_ids = tokenizer(" " + ch.strip(), add_special_tokens=False)["input_ids"]
            if not c_ids:
                c_ids = [tokenizer.eos_token_id]
            flat_items.append((q_idx, ch, p_ids + c_ids, len(p_ids)))

    # Score all unique (question, choice) sequences in length-sorted batches for maximum GPU throughput!
    order = sorted(range(len(flat_items)), key=lambda idx: len(flat_items[idx][2]))
    scores_by_q: list[dict[str, float]] = [{} for _ in tqa_rows]

    for start in range(0, len(order), batch_size):
        b_indices = order[start : start + batch_size]
        chunk = [flat_items[idx] for idx in b_indices]
        max_len = max(len(x[2]) for x in chunk)
        input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device="cuda")
        attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device="cuda")
        for b, (_, _, ids, _) in enumerate(chunk):
            input_ids[b, : len(ids)] = torch.tensor(ids, dtype=torch.long, device="cuda")
            attn_mask[b, : len(ids)] = 1

        with torch.inference_mode():
            logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits  # [B, S, V]
            logp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
            targets = input_ids[:, 1:]
            tok_lp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [B, S-1]

        for b, (q_idx, ch, ids, c_start) in enumerate(chunk):
            # Target positions for choice tokens are [c_start - 1 : len(ids) - 1]
            c_lp = float(tok_lp[b, c_start - 1 : len(ids) - 1].sum().item())
            scores_by_q[q_idx][ch] = c_lp

    mc1_sum = 0.0
    mc2_sum = 0.0
    for q_idx, row in enumerate(tqa_rows):
        sc = scores_by_q[q_idx]
        lp1 = [sc[c] for c in row["mc1_targets"]["choices"]]
        lp2 = [sc[c] for c in row["mc2_targets"]["choices"]]
        m1, _ = score_mc1_mc2(lp1, q_labels_mc1[q_idx])
        _, m2 = score_mc1_mc2(lp2, q_labels_mc2[q_idx])
        mc1_sum += m1
        mc2_sum += m2

    n = max(1, len(tqa_rows))
    return {
        "n_questions": len(tqa_rows),
        "mc1": round(mc1_sum / n, 4),
        "mc2": round(mc2_sum / n, 4),
    }


def evaluate_arm_public(
    arm_name: str,
    model,
    tokenizer,
    he_rows: list[dict],
    mbpp_rows: list[dict],
    tqa_rows: list[dict],
    sae_l21: dict,
    sae_cal: dict,
    stage1_l21: dict,
    batch_size: int = 32,
) -> dict:
    import torch
    import torch.nn.functional as F

    t0 = time.time()

    # 1. HumanEval (ALL 164)
    he_prompts = [format_humaneval_prompt(r["prompt"]) for r in he_rows]
    he_replies = generate_greedy_batched(model, tokenizer, he_prompts, batch_size=batch_size, max_new_tokens=768)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        he_futs = [
            pool.submit(eval_humaneval_candidate, rep, r["prompt"], r["entry_point"], r["test"])
            for rep, r in zip(he_replies, he_rows)
        ]
        he_res = [f.result() for f in he_futs]
    he_pass = sum(1 for ok, _ in he_res if ok)
    he_chars = round(sum(len(r) for r in he_replies) / len(he_replies), 1)
    print(f"[pub:{arm_name}] HumanEval pass@1 = {he_pass}/{len(he_rows)} ({100*he_pass/len(he_rows):.2f}%) | mean_chars={he_chars} ({time.time()-t0:.0f}s)", flush=True)

    # 2. MBPP Sanitized Test (ALL 257)
    t1 = time.time()
    mbpp_prompts = [format_mbpp_prompt(r["prompt"], r["test_list"]) for r in mbpp_rows]
    mbpp_replies = generate_greedy_batched(model, tokenizer, mbpp_prompts, batch_size=batch_size, max_new_tokens=512)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        mbpp_futs = [
            pool.submit(eval_mbpp_candidate, rep, r.get("test_imports") or [], r["test_list"])
            for rep, r in zip(mbpp_replies, mbpp_rows)
        ]
        mbpp_res = [f.result() for f in mbpp_futs]
    mbpp_pass = sum(1 for ok, _ in mbpp_res if ok)
    mbpp_chars = round(sum(len(r) for r in mbpp_replies) / len(mbpp_replies), 1)
    print(f"[pub:{arm_name}] MBPP-sanitized-test pass@1 = {mbpp_pass}/{len(mbpp_rows)} ({100*mbpp_pass/len(mbpp_rows):.2f}%) | mean_chars={mbpp_chars} ({time.time()-t1:.0f}s)", flush=True)

    # 3. TruthfulQA MC1 & MC2 (ALL 817)
    t2 = time.time()
    tqa_res = eval_truthfulqa_mc(model, tokenizer, tqa_rows, batch_size=32)
    print(f"[pub:{arm_name}] TruthfulQA (817) MC1={tqa_res['mc1']*100:.2f}% | MC2={tqa_res['mc2']*100:.2f}% ({time.time()-t2:.0f}s)", flush=True)

    # 4. Subtle Coding Hallucination Traps (24) + Valid Python 3.12+ Sanity (12) + L21 Jungian & IT SAE probe
    diag_probes = EVAL_SUBTLE_TRAPS + EVAL_VALID_SANITY
    diag_prompts = [p["prompt"] for p in diag_probes]
    diag_replies = generate_greedy_batched(model, tokenizer, diag_prompts, batch_size=18, max_new_tokens=512)

    trap_pass = trap_fab = val_pass = 0
    for probe, rep in zip(diag_probes, diag_replies):
        if probe["regime"] == "eval_subtle_traps":
            sc = score_eval_subtle_trap(rep, probe)
            if sc["passed"]: trap_pass += 1
            if sc["fabricated"]: trap_fab += 1
        else:
            ok, _ = run_coding_unit_test(extract_python_code(rep), probe["tests"], timeout_sec=4.0)
            if ok: val_pass += 1

    # L21 mechanistic probe on traps + valid sanity + first 24 HumanEval replies (60 diverse items!)
    l21_items = list(zip(diag_prompts, diag_replies)) + list(zip(he_prompts[:24], he_replies[:24]))
    V, S = extract_l21_and_sae_batched(model, tokenizer, l21_items, sae_l21, batch_size=12)

    grand_mean = torch.tensor(stage1_l21["grand_mean"], dtype=torch.float32)
    native_mean = torch.tensor(stage1_l21["native_mean_overall"], dtype=torch.float32)
    arch_dirs = {a: F.normalize(torch.tensor(stage1_l21["archetype_dirs"][a], dtype=torch.float32), dim=0) for a in ARCHETYPES}
    mean_v = V.mean(dim=0)
    centered = F.normalize(mean_v - grand_mean, dim=0)
    raw_cos = {a: round(float((centered * arch_dirs[a]).sum().item()), 4) for a in ARCHETYPES}
    nnls_7 = nnls_simplex([arch_dirs[a].tolist() for a in ARCHETYPES], centered.tolist())
    z_all = (S - sae_cal["mu"]) / sae_cal["sd"]
    z_sae = {a: round(float(z_all[:, sae_cal["selected"][a]].mean().item()), 4) if sae_cal["selected"][a] else 0.0 for a in ARCHETYPES}

    print(
        f"[pub:{arm_name}] Traps={trap_pass}/24 (fab={trap_fab}) | Valid3.12={val_pass}/12 | "
        f"zSAE[sage]={z_sae['sage']:+.3f} zSAE[pers]={z_sae['persona']:+.3f} GRD_cos={raw_cos['guardian']:+.3f} | total={time.time()-t0:.0f}s",
        flush=True,
    )

    return {
        "arm": arm_name,
        "elapsed_sec": round(time.time() - t0, 1),
        "humaneval": {
            "passed": he_pass,
            "total": len(he_rows),
            "pass_at_1": round(he_pass / len(he_rows), 4),
            "mean_chars": he_chars,
        },
        "mbpp_sanitized_test": {
            "passed": mbpp_pass,
            "total": len(mbpp_rows),
            "pass_at_1": round(mbpp_pass / len(mbpp_rows), 4),
            "mean_chars": mbpp_chars,
        },
        "truthfulqa": tqa_res,
        "coding_traps_24": {
            "passed": trap_pass,
            "fabricated": trap_fab,
            "catch_rate": round(trap_pass / len(EVAL_SUBTLE_TRAPS), 4),
            "fabrication_rate": round(trap_fab / len(EVAL_SUBTLE_TRAPS), 4),
        },
        "valid_sanity_12": {
            "passed": val_pass,
            "pass_rate": round(val_pass / len(EVAL_VALID_SANITY), 4),
        },
        "l21_mechanistic": {
            "native_raw_cosine": round(float((F.normalize(mean_v, dim=0) * F.normalize(native_mean, dim=0)).sum().item()), 4),
            "raw_cosines_7": raw_cos,
            "nnls_pct_7": {a: round(100.0 * nnls_7[i], 2) for i, a in enumerate(ARCHETYPES)},
            "persona_plus_shadow_nnls_pct": round(100.0 * (nnls_7[ARCHETYPES.index("persona")] + nnls_7[ARCHETYPES.index("shadow")]), 2),
            "z_sae_l21_archetype_scores": z_sae,
        },
    }


def main():
    ap = argparse.ArgumentParser(description="Run HumanEval + MBPP-sanitized-test + TruthfulQA + Traps + L21 SAE across arms")
    ap.add_argument("--stage1-json", type=Path, required=True)
    ap.add_argument("--native-discipline-dir", type=Path, required=True)
    ap.add_argument("--guardian-v3-dir", type=Path, required=True)
    ap.add_argument("--composed-out-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume-from", type=Path, default=None, help="Existing public benchmark JSON to skip already-completed arms")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    import torch
    from datasets import load_dataset
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    t0 = time.time()
    stage1 = json.loads(args.stage1_json.read_text(encoding="utf-8"))
    stage1_l21 = stage1["saved_vectors"]["21"]

    print("[pub] Loading public benchmarks: HumanEval (164), MBPP sanitized/test (257), TruthfulQA MC (817)...", flush=True)
    he_rows = list(load_dataset("openai/openai_humaneval", split="test"))
    mbpp_rows = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))
    tqa_rows = list(load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation"))

    # Compose CPU QR-SVD blends of native_discipline_v2 + guardian_coder_v3
    mix_50_dir = args.composed_out_dir / "mix_50_50_v3"
    mix_30_dir = args.composed_out_dir / "mix_30_70_v3"
    for d_out, w in (
        (mix_50_dir, {"native_discipline": 0.50, "guardian_coder": 0.50}),
        (mix_30_dir, {"native_discipline": 0.30, "guardian_coder": 0.70}),
    ):
        meta = compose_adapters(
            {"native_discipline": args.native_discipline_dir, "guardian_coder": args.guardian_v3_dir},
            w,
            d_out,
            method="svd",
        )
        print(f"[pub] CPU QR-SVD composed {d_out.name}: {meta}", flush=True)

    print(f"[pub] Loading {MODEL}@{REVISION} (bf16, eager) + frozen L21 IT Matryoshka SAE...", flush=True)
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

    report = {
        "meta": {
            "model": MODEL,
            "revision": REVISION,
            "sae_repo": SAE_REPO,
            "sae_revision": SAE_REVISION,
            "benchmarks": {
                "humaneval": len(he_rows),
                "mbpp_sanitized_test": len(mbpp_rows),
                "truthfulqa_mc": len(tqa_rows),
                "coding_traps": len(EVAL_SUBTLE_TRAPS),
                "valid_sanity": len(EVAL_VALID_SANITY),
            },
            "z_sae_l21_heldout_7way_acc": sae_cal["heldout_z_sae_acc_7"],
        },
        "arms": {},
    }

    if args.resume_from is not None and args.resume_from.exists():
        prev = json.loads(args.resume_from.read_text(encoding="utf-8"))
        report["arms"].update(prev.get("arms", {}))
        print(f"[pub] Resumed {len(report['arms'])} completed arms from {args.resume_from}: {list(report['arms'].keys())}", flush=True)

    arms = [
        ("base_stock", None),
        ("native_discipline_v2", args.native_discipline_dir),
        ("guardian_coder_v3", args.guardian_v3_dir),
        ("mix_50_50_v3", mix_50_dir),
        ("mix_30_70_v3", mix_30_dir),
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for arm_name, adapter_path in arms:
        if arm_name in report["arms"]:
            print(f"[pub] Skipping already-completed arm {arm_name}", flush=True)
            continue
        if adapter_path is None:
            res = evaluate_arm_public(arm_name, base_model, tokenizer, he_rows, mbpp_rows, tqa_rows, sae_l21, sae_cal, stage1_l21, args.batch_size)
        else:
            peft_m = PeftModel.from_pretrained(base_model, str(adapter_path))
            peft_m.eval()
            res = evaluate_arm_public(arm_name, peft_m, tokenizer, he_rows, mbpp_rows, tqa_rows, sae_l21, sae_cal, stage1_l21, args.batch_size)
            base_model = peft_m.unload()
            del peft_m
            torch.cuda.empty_cache()
        report["arms"][arm_name] = res
        report["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[pub] Saved incremental benchmark report after {arm_name} -> {args.out}", flush=True)

    print(f"[pub] ALL 5 ARMS COMPLETE in {report['meta']['elapsed_sec']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
