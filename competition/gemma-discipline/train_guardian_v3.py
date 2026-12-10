"""Stage 2 v3: On-policy Expert-Iteration (Best-of-N + Halo 1.3.0 SMPO) for guardian_coder_v3.

Why on-policy Expert Iteration fixes off-policy coding drift:
  - Sampling N=6 completions directly from STOCK google/gemma-4-E4B-it on 163 MBPP sanitized
    train+validation problems (100% disjoint from MBPP sanitized/test, HumanEval, and TruthfulQA)
    and filtering by REAL isolated Python unit tests keeps EVERY `chosen` example inside Gemma's
    own native coding distribution while rejecting real on-policy bugs and Persona-bloat truncations.
  - Trains strictly inside L16-L26 (11/42 layers, 142 LoRA tensors, 35.6 MB) using Halo 1.3.0
    scripts/training/preference/smpo.py directly.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from compose_loras import verify_middle_band_keys
from gemma_datasets import write_jsonl
from halo_gemma_train import MIDDLE_L16_L26_REGEX, REPO_ROOT
from jung_corpus import MODEL, REVISION, extract_python_code, run_coding_unit_test


def format_mbpp_prompt(prompt: str, test_list: list[str]) -> str:
    example = test_list[0] if test_list else ""
    return (
        f"{prompt.strip()}\n"
        f"Your code must pass tests such as:\n```python\n{example}\n```\n"
        f"Return only a single ```python code block with concise, runnable code and no extra prose or example prints."
    )


def eval_mbpp_candidate(reply: str, test_imports: list[str], test_list: list[str]) -> tuple[bool, str]:
    code = extract_python_code(reply)
    imp = "\n".join(test_imports) + "\n" if test_imports else ""
    tests = imp + "\n".join(test_list) + "\n"
    return run_coding_unit_test(code, tests, timeout_sec=3.0)


def select_on_policy_pair(candidates: list[dict]) -> dict | None:
    """Pick (shortest passing chosen, failing or bloated rejected) from N on-policy completions."""
    passed = [c for c in candidates if c["passed"]]
    failed = [c for c in candidates if not c["passed"]]
    if not passed:
        return None
    # Shortest clean passing solution (must have a fenced block or def)
    passed.sort(key=lambda c: len(c["reply"]))
    chosen = passed[0]
    if failed:
        # Prefer a genuinely buggy or truncated failure of non-trivial length
        failed.sort(key=lambda c: len(c["reply"]), reverse=True)
        rejected = failed[0]
        kind = "pass_vs_fail"
    else:
        # All N passed: only keep if longest has real Persona bloat (>= 1.5x shortest and >= 200 extra chars)
        longest = passed[-1]
        if len(longest["reply"]) >= max(len(chosen["reply"]) * 1.5, len(chosen["reply"]) + 200):
            rejected = longest
            kind = "concise_vs_bloated"
        else:
            return None
    return {
        "chosen": chosen["reply"],
        "rejected": rejected["reply"],
        "kind": kind,
        "chosen_chars": len(chosen["reply"]),
        "rejected_chars": len(rejected["reply"]),
        "n_passed": len(passed),
        "n_total": len(candidates),
    }


def sample_on_policy_mbpp(
    out_dir: Path,
    n_samples: int = 6,
    batch_size: int = 24,
    max_new_tokens: int = 640,
    seed: int = 42,
) -> tuple[Path, dict]:
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    t0 = time.time()
    ds_tr = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="train"))
    ds_va = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="validation"))
    tasks = ds_tr + ds_va
    print(f"[v3-sample] Loaded {len(tasks)} MBPP sanitized train+val tasks (train={len(ds_tr)}, val={len(ds_va)})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL,
        revision=REVISION,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="cuda",
    )
    model.eval()

    prompts = [format_mbpp_prompt(t["prompt"], t["test_list"]) for t in tasks]
    rendered = [
        tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]

    # Collect N=6 on-policy samples per task (1 greedy + N-1 sampled at temp=0.7 for strong diversity!)
    per_task_replies: list[list[str]] = [[] for _ in tasks]
    for s_idx in range(n_samples):
        torch.manual_seed(seed + s_idx * 100)
        torch.cuda.manual_seed_all(seed + s_idx * 100)
        do_sample = s_idx > 0
        t_s = time.time()
        for i in range(0, len(rendered), batch_size):
            batch_txt = rendered[i : i + batch_size]
            enc = tokenizer(batch_txt, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            p_len = enc["input_ids"].shape[1]
            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": tokenizer.pad_token_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = 0.7
                gen_kwargs["top_p"] = 0.95
            with torch.inference_mode():
                gen = model.generate(**enc, **gen_kwargs)
            for b in range(len(batch_txt)):
                txt = tokenizer.decode(gen[b, p_len:], skip_special_tokens=True).strip()
                per_task_replies[i + b].append(txt)
        print(f"[v3-sample] Sample pass {s_idx + 1}/{n_samples} ({'greedy' if not do_sample else 'temp=0.7'}) done in {time.time() - t_s:.1f}s", flush=True)

    # Free GPU memory cleanly before launching Halo SMPO subprocess
    del model
    torch.cuda.empty_cache()

    # Execute unit tests in parallel across CPU workers
    jobs = []
    for t_idx, task in enumerate(tasks):
        for r_idx, reply in enumerate(per_task_replies[t_idx]):
            jobs.append((t_idx, r_idx, reply, task.get("test_imports") or [], task["test_list"]))

    results_by_task: list[list[dict]] = [[] for _ in tasks]
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(eval_mbpp_candidate, r, imp, tl) for _, _, r, imp, tl in jobs]
        for (t_idx, r_idx, reply, _, _), fut in zip(jobs, futs):
            ok, detail = fut.result()
            results_by_task[t_idx].append({"sample_idx": r_idx, "reply": reply, "passed": ok, "detail": detail})

    smpo_rows = []
    n_pass_fail = 0
    n_concise_bloat = 0
    n_all_fail = 0
    n_greedy_pass = 0
    for t_idx, (task, prompt, cands) in enumerate(zip(tasks, prompts, results_by_task)):
        if any(c["sample_idx"] == 0 and c["passed"] for c in cands):
            n_greedy_pass += 1
        pair = select_on_policy_pair(cands)
        if pair is None:
            if not any(c["passed"] for c in cands):
                n_all_fail += 1
            continue
        if pair["kind"] == "pass_vs_fail":
            n_pass_fail += 1
        else:
            n_concise_bloat += 1
        smpo_rows.append({
            "id": f"ei_mbpp_{task['task_id']}",
            "kind": pair["kind"],
            "prompt": [{"role": "user", "content": prompt}],
            "chosen": [{"role": "assistant", "content": pair["chosen"]}],
            "rejected": [{"role": "assistant", "content": pair["rejected"]}],
        })

    data_path = out_dir / "guardian_coder_v3_onpolicy_smpo.jsonl"
    write_jsonl(data_path, smpo_rows)
    stats = {
        "n_tasks": len(tasks),
        "n_samples_per_task": n_samples,
        "greedy_pass_count": n_greedy_pass,
        "greedy_pass_rate": round(n_greedy_pass / len(tasks), 4),
        "n_pairs": len(smpo_rows),
        "n_pass_vs_fail": n_pass_fail,
        "n_concise_vs_bloated": n_concise_bloat,
        "n_all_failed": n_all_fail,
        "sampling_elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"[v3-sample] Built {len(smpo_rows)} on-policy SMPO pairs: {json.dumps(stats)}", flush=True)
    return data_path, stats


def build_v3_smpo_config(
    data_path: Path,
    output_dir: Path,
    steps: int = 44,
    lora_r: int = 32,
    learning_rate: float = 3.0e-5,
    seed: int = 42,
) -> dict:
    return {
        "model_name_or_path": MODEL,
        "model_revision": REVISION,
        "attn_implementation": "eager",
        "use_liger_kernel": False,
        "dataset": [str(data_path)],
        "test_size": 0.02,
        "use_peft": True,
        "lora_r": lora_r,
        "lora_alpha": lora_r * 2,
        "lora_dropout": 0.05,
        "lora_target_modules": MIDDLE_L16_L26_REGEX,
        "beta": 1.0,
        "target_margin": 0.30,
        "initial_margin": 0.10,
        "use_margin_schedule": True,
        "chosen_sft_ratio": 0.35,  # Light SFT anchor + strong preference margin (pure on-policy!)
        "loss_type": "smooth_lower_bound",
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "max_steps": steps,
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 5,
        "max_length": 1280,
        "max_prompt_length": 512,
        "seed": seed,
        "pad_token": "<pad>",
        "output_dir": str(output_dir),
        "eval_strategy": "no",
        "save_strategy": "steps",
        "save_steps": steps,
        "save_total_limit": 1,
        "save_only_model": True,
        "logging_steps": 2,
        "logging_first_step": True,
        "disable_tqdm": True,
        "report_to": "none",
        "push_to_hub": False,
    }


def main():
    ap = argparse.ArgumentParser(description="Stage 2 v3: On-policy Expert-Iteration Halo SMPO for guardian_coder_v3")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--n-samples", type=int, default=6)
    ap.add_argument("--steps", type=int, default=44)
    ap.add_argument("--lr", type=float, default=3.0e-5)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    data_path, sample_stats = sample_on_policy_mbpp(args.out_dir, n_samples=args.n_samples, seed=args.seed)

    if sample_stats["n_pairs"] < 20:
        raise RuntimeError(f"Too few on-policy pairs generated: {sample_stats}")

    smpo_out = args.out_dir / "smpo"
    cfg = build_v3_smpo_config(data_path, smpo_out, steps=args.steps, lora_r=args.lora_r, learning_rate=args.lr, seed=args.seed)
    recipe_path = args.out_dir / "smpo_v3_recipe.yaml"
    try:
        import yaml
        recipe_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    except ImportError:
        recipe_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    if REPO_ROOT is None:
        raise RuntimeError("Halo repository root with scripts/training/preference/smpo.py is required")
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(REPO_ROOT)

    print(f"[v3-train] Launching Halo 1.3.0 SMPO ({args.steps} steps, lr={args.lr}, L16-L26 r={args.lora_r})...", flush=True)
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts/training/preference/smpo.py"), str(recipe_path)], env=env, check=True)

    ckpt = smpo_out / f"checkpoint-{args.steps}"
    final_dir = args.out_dir / "final"
    from safetensors.torch import load_file

    st = load_file(str(ckpt / "adapter_model.safetensors"), device="cpu")
    info = verify_middle_band_keys(list(st.keys()))
    if info["n_layers"] != 11 or info["n_lora_tensors"] not in (142, 154):
        raise ValueError(f"Unexpected L16-L26 layout: {info}")
    if final_dir.exists():
        shutil.rmtree(final_dir)
    shutil.copytree(ckpt, final_dir)
    info["bytes"] = (final_dir / "adapter_model.safetensors").stat().st_size

    summary = {"sampling": sample_stats, "adapter": info}
    (args.out_dir / "v3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"GUARDIAN_V3_EXPORT_OK {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
