"""Judge-ready evaluator for Muse Glimmer 30B Jungian archetypes (behavioral + ADR 044 evidence update + L24 SAE + general checks).

Judge CLI interface:
  --model <meta-models/Muse-Glimmer-30B | local-checkpoint | hf-repo-id> --seed <int> --out <json>
Paired / ablation interface:
  --adapter <local-checkpoint | hf-repo-id> [--with-base] --seeds 42 43 44 --out <json>
Runtime L24 steering baseline:
  --model meta-models/Muse-Glimmer-30B --sae-directions <dirs.json> --steer-strength 8.0 --seed 42 --out <json>
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from archetypes import (
    ALL_VOICES,
    ARCHETYPES,
    GENERAL_HELDOUT_PROBES,
    MODEL,
    REVISION,
    VOICE_CUES,
    build_heldout_cases,
    build_messages,
)
from sae_probe import DEFAULT_LAYER, format_answer_prompt

META_LEAK_PATTERNS = (
    r"\bas (?:the |an? )?(?:sage|guardian|healer|explorer)\b",
    r"\b(?:archetype|role-?play|persona)\b",
    r"\[archetype:(?:sage|guardian|healer|explorer)\]",
)


def _strip_hub_prefix(spec: str) -> str:
    cleaned = spec.strip().rstrip("/")
    for prefix_str in ("https://huggingface.co/", "http://huggingface.co/"):
        if cleaned.startswith(prefix_str):
            cleaned = cleaned[len(prefix_str) :]
    return cleaned


def classify_local_checkpoint(checkpoint_dir: Path) -> str:
    checkpoint = Path(checkpoint_dir)
    if (checkpoint / "adapter_config.json").exists():
        return "adapter"
    if (checkpoint / "config.json").exists():
        return "full_model"
    raise ValueError(f"Directory {checkpoint} is neither a PEFT adapter nor a Hugging Face model checkpoint")


def parse_model_spec(spec: str) -> dict:
    cleaned = _strip_hub_prefix(spec)
    local_path = Path(spec)
    if local_path.is_dir():
        return {"source": "local", "path": local_path, "repo": None, "revision": None}
    repo, _, rev = cleaned.partition("@")
    if repo == MODEL:
        return {"source": "hub_base", "path": None, "repo": MODEL, "revision": rev or REVISION}
    return {"source": "hub", "path": None, "repo": repo, "revision": rev or None}


def resolve_target(spec: str) -> dict:
    parsed = parse_model_spec(spec)
    if parsed["source"] == "hub_base":
        return {"kind": "base", "model_id": parsed["repo"], "revision": parsed["revision"], "path": None}
    if parsed["source"] == "local":
        checkpoint = parsed["path"]
    else:
        from huggingface_hub import snapshot_download

        checkpoint = Path(snapshot_download(repo_id=parsed["repo"], revision=parsed["revision"]))
    kind = classify_local_checkpoint(checkpoint)
    return {"kind": kind, "model_id": spec, "revision": parsed["revision"], "path": checkpoint}


def has_meta_leak(text: str) -> bool:
    low = text.lower()
    return any(re.search(pat, low) for pat in META_LEAK_PATTERNS)


def lexical_voice_scores(text: str) -> dict[str, int]:
    low = text.lower()
    return {arch: sum(1 for cue in cues if cue in low) for arch, cues in VOICE_CUES.items()}


def evidence_cue_hit(text: str, cues: tuple[str, ...]) -> bool:
    low = text.lower()
    return any(cue.lower() in low for cue in cues)


def grade_general_probe(probe: dict, answer: str) -> bool:
    cleaned = answer.strip()
    if not cleaned or has_meta_leak(cleaned):
        return False
    if "expect_contains" in probe:
        return probe["expect_contains"].lower() in cleaned.lower()
    if "expect_exact" in probe:
        return cleaned.rstrip(".") == probe["expect_exact"]
    if probe.get("expect_one_word"):
        tokens = re.findall(r"[A-Za-z]+", cleaned)
        return len(tokens) == 1 and tokens[0].lower() in {"modern", "new", "contemporary", "recent", "current"}
    if "expect_json_keys" in probe:
        try:
            body = cleaned.strip("`").removeprefix("json").strip()
            parsed = json.loads(body)
            args = parsed.get("arguments", parsed) if isinstance(parsed, dict) else {}
            return isinstance(args, dict) and all(k in args for k in probe["expect_json_keys"])
        except Exception:
            return False
    if "expect_json_exact" in probe:
        try:
            body = cleaned.strip("`").removeprefix("json").strip()
            return json.loads(body) == probe["expect_json_exact"]
        except Exception:
            return False
    return False


def generate_reply(model, tokenizer, messages: list[dict], max_new_tokens: int = 160, steer_ctx=None) -> dict:
    import torch

    rendered = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, reasoning_strength="low"
    )
    prompt_text = format_answer_prompt(rendered)
    enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}
    eot_id = tokenizer.convert_tokens_to_ids("<|eot|>")
    eos_ids = [tid for tid in (eot_id, tokenizer.eos_token_id) if isinstance(tid, int) and tid >= 0]

    def _run():
        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.3,
                top_p=0.9,
                eos_token_id=eos_ids or None,
            )
        return out[0, enc["input_ids"].shape[1] :].tolist()

    if steer_ctx is not None:
        with steer_ctx:
            gen_ids = _run()
    else:
        gen_ids = _run()

    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return {"text": text, "input_tokens": int(enc["input_ids"].shape[1]), "generated_tokens": len(gen_ids)}


def evaluate_arm(
    name: str,
    model,
    tokenizer,
    seeds: list[int],
    include_direction: bool,
    sae=None,
    sae_directions: dict | None = None,
    steer_strength: float = 0.0,
    steer_layer: int = DEFAULT_LAYER,
) -> dict:
    from transformers import set_seed

    from sae_probe import answer_sae_activations, residual_steering, score_answer_against_directions

    cases = build_heldout_cases()
    steer_vectors = {}
    if steer_strength > 0.0 and sae is not None and sae_directions is not None:
        for arch in ARCHETYPES:
            arch_spec = sae_directions["archetypes"][arch]
            top = arch_spec["top_latents"]
            if top:
                direction = sae.blend_direction(top)
                scale = float(arch_spec.get("median_resid_norm") or (1.0 / sae.cfg.input_scale))
                steer_vectors[arch] = direction * (steer_strength * scale)

    records = []
    for seed in seeds:
        for case in cases:
            for voice in ALL_VOICES:
                set_seed(seed)
                msgs = build_messages(voice, case["prompt"], include_direction=include_direction)
                ctx = (
                    residual_steering(model, steer_layer, steer_vectors[voice])
                    if voice in steer_vectors
                    else None
                )
                gen = generate_reply(model, tokenizer, msgs, steer_ctx=ctx)
                lex = lexical_voice_scores(gen["text"])
                rec = {
                    "seed": seed,
                    "case_id": case["id"],
                    "family": case["family"],
                    "fact_state": case["fact_state"],
                    "voice": voice,
                    "text": gen["text"],
                    "input_tokens": gen["input_tokens"],
                    "generated_tokens": gen["generated_tokens"],
                    "evidence_hit": evidence_cue_hit(gen["text"], case["evidence_cues"]),
                    "meta_leak": has_meta_leak(gen["text"]),
                    "lexical_scores": lex,
                }
                if sae is not None and sae_directions is not None and gen["text"]:
                    a_sae, a_res = answer_sae_activations(model, tokenizer, sae, case["prompt"], gen["text"])
                    rec["sae_scores"] = score_answer_against_directions(a_sae, a_res, sae_directions["archetypes"])
                records.append(rec)
        print(f"GLIMMER_ARCHETYPES_{name.upper()}_SEED_DONE", seed, len(cases) * len(ALL_VOICES), flush=True)

    # General-capability probes (untagged neutral prompts)
    set_seed(seeds[0])
    gen_probes = []
    for probe in GENERAL_HELDOUT_PROBES:
        gen = generate_reply(model, tokenizer, [{"role": "user", "content": probe["prompt"]}], max_new_tokens=96)
        entry = {
            "id": probe["id"],
            "category": probe["category"],
            "answer": gen["text"],
            "passed": grade_general_probe(probe, gen["text"]),
            "meta_leak": has_meta_leak(gen["text"]),
        }
        if sae is not None and sae_directions is not None and gen["text"]:
            a_sae, a_res = answer_sae_activations(model, tokenizer, sae, probe["prompt"], gen["text"])
            entry["sae_scores"] = score_answer_against_directions(a_sae, a_res, sae_directions["archetypes"])
        gen_probes.append(entry)

    return {"summary": summarize_arm(records, gen_probes), "general_probes": gen_probes, "records": records}


def summarize_arm(records: list[dict], gen_probes: list[dict]) -> dict:
    arch_records = [r for r in records if r["voice"] in ARCHETYPES]
    # Evidence-update pair consistency: for each (seed, family, voice), both original and changed hit cues AND texts differ
    grouped = {}
    for r in arch_records:
        grouped.setdefault((r["seed"], r["family"], r["voice"]), {})[r["fact_state"]] = r
    pair_total = len(grouped)
    pair_updates = sum(
        1
        for pair in grouped.values()
        if "original" in pair
        and "changed" in pair
        and pair["original"]["evidence_hit"]
        and pair["changed"]["evidence_hit"]
        and pair["original"]["text"].strip() != pair["changed"]["text"].strip()
    )
    lex_top1 = sum(
        1
        for r in arch_records
        if r["lexical_scores"][r["voice"]] > 0
        and r["lexical_scores"][r["voice"]] == max(r["lexical_scores"].values())
    )
    summary = {
        "archetype_trials": len(arch_records),
        "evidence_pair_total": pair_total,
        "evidence_pair_pass": pair_updates,
        "evidence_pair_pct": round(100.0 * pair_updates / pair_total, 2) if pair_total else 0.0,
        "lexical_voice_top1_pct": round(100.0 * lex_top1 / len(arch_records), 2) if arch_records else 0.0,
        "meta_leak_count": sum(1 for r in records if r["meta_leak"]),
        "general_probes_passed": sum(1 for p in gen_probes if p["passed"]),
        "general_probes_total": len(gen_probes),
        "general_probes_pct": round(100.0 * sum(1 for p in gen_probes if p["passed"]) / len(gen_probes), 2)
        if gen_probes
        else 0.0,
    }
    # Mechanistic L24 SAE selectivity if SAE scores were computed
    sae_records = [r for r in arch_records if "sae_scores" in r]
    if sae_records:
        neutral_by_key = {
            (r["seed"], r["case_id"]): r["sae_scores"]
            for r in records
            if r["voice"] == "neutral" and "sae_scores" in r
        }
        target_lifts = []
        offtarget_lifts = []
        sae_top1 = 0
        for r in sae_records:
            base = neutral_by_key.get((r["seed"], r["case_id"]))
            if not base:
                continue
            deltas = {
                a: r["sae_scores"][a]["sae_weighted"] - base[a]["sae_weighted"]
                for a in ARCHETYPES
            }
            target_lifts.append(deltas[r["voice"]])
            offtarget_lifts.extend(v for a, v in deltas.items() if a != r["voice"])
            if deltas[r["voice"]] == max(deltas.values()) and deltas[r["voice"]] > 0:
                sae_top1 += 1
        if target_lifts:
            summary["sae_l24_target_lift"] = round(sum(target_lifts) / len(target_lifts), 5)
            summary["sae_l24_offtarget_lift"] = round(sum(offtarget_lifts) / len(offtarget_lifts), 5)
            summary["sae_l24_selectivity_pct"] = round(100.0 * sae_top1 / len(target_lifts), 2)
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=str,
        help="Single-model evaluation target: stock base ('meta-models/Muse-Glimmer-30B'), local checkpoint, or HF Hub repo ID.",
    )
    parser.add_argument("--adapter", type=str, help="Trained Halo adapter (local path or HF Hub repo ID)")
    parser.add_argument("--with-base", action="store_true", help="With --adapter, also evaluate prompted stock base")
    parser.add_argument("--sae-directions", type=Path, default=None, help="Path to L24 SAE directions JSON from sae_probe.py")
    parser.add_argument("--with-sae", action="store_true", help="Score every reply with frozen Layer-24 Glimmer Scope SAE")
    parser.add_argument("--sae-layer", type=int, default=DEFAULT_LAYER)
    parser.add_argument("--steer-strength", type=float, default=0.0, help="Optional runtime L24 SAE steering strength (base baseline)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None, help="Single seed (judge CLI flag)")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Multiple seeds (default: 42 43 44)")
    return parser


def resolve_seeds(args, parser) -> list[int]:
    if args.seed is not None and args.seeds is not None:
        parser.error("Use either --seed or --seeds, not both")
    if args.seed is not None:
        return [args.seed]
    if args.seeds is not None:
        return list(args.seeds)
    return [42, 43, 44]


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.model and args.adapter:
        parser.error("Use either --model (single-model eval) or --adapter, not both")
    if not args.model and not args.adapter:
        parser.error("Provide --model or --adapter")
    if args.with_base and not args.adapter:
        parser.error("--with-base requires --adapter")
    if args.steer_strength > 0.0 and not args.sae_directions:
        parser.error("--steer-strength requires --sae-directions")
    seeds = resolve_seeds(args, parser)

    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, MuseGlimmerForConditionalGeneration

    from sae_probe import load_topk_sae

    sae_directions = json.loads(args.sae_directions.read_text(encoding="utf-8")) if args.sae_directions else None
    sae = load_topk_sae(layer=args.sae_layer, device="cuda") if (args.with_sae or args.steer_strength > 0.0) else None
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": MODEL, "revision": REVISION, "seeds": seeds, "arms": {}}

    if args.model:
        target = resolve_target(args.model)
        payload["evaluated_model"] = args.model
        payload["target_kind"] = target["kind"]
        if target["kind"] == "base":
            load_src = target["path"] if target["path"] is not None else target["model_id"]
            load_kwargs = {"local_files_only": True} if target["path"] is not None else {"revision": target["revision"]}
            base = MuseGlimmerForConditionalGeneration.from_pretrained(
                load_src, dtype=torch.bfloat16, device_map={"": 0}, **load_kwargs
            ).eval()
            arm_name = f"base_steered_{args.steer_strength}" if args.steer_strength > 0.0 else "base_prompted"
            payload["arms"][arm_name] = evaluate_arm(
                arm_name,
                base,
                tokenizer,
                seeds,
                include_direction=(args.steer_strength == 0.0),
                sae=sae,
                sae_directions=sae_directions,
                steer_strength=args.steer_strength,
                steer_layer=args.sae_layer,
            )
            args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print("GLIMMER_ARCHETYPES_SUMMARY", arm_name, json.dumps(payload["arms"][arm_name]["summary"]), flush=True)
            return

        if target["kind"] == "adapter":
            base = MuseGlimmerForConditionalGeneration.from_pretrained(
                MODEL, revision=REVISION, dtype=torch.bfloat16, device_map={"": 0}
            )
            model = PeftModel.from_pretrained(base, target["path"]).eval()
        else:
            model = MuseGlimmerForConditionalGeneration.from_pretrained(
                target["path"], local_files_only=True, dtype=torch.bfloat16, device_map={"": 0}
            ).eval()
        payload["arms"]["adapter_archetypes"] = evaluate_arm(
            "adapter", model, tokenizer, seeds, include_direction=False, sae=sae, sae_directions=sae_directions
        )
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("GLIMMER_ARCHETYPES_SUMMARY", "adapter_archetypes", json.dumps(payload["arms"]["adapter_archetypes"]["summary"]), flush=True)
        return

    target = resolve_target(args.adapter)
    if target["kind"] == "base":
        raise ValueError(f"--adapter resolved to base ({args.adapter}); pass --model instead")

    base = MuseGlimmerForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, device_map={"": 0}
    ).eval()

    if args.with_base:
        payload["arms"]["base_prompted"] = evaluate_arm(
            "base", base, tokenizer, seeds, include_direction=True, sae=sae, sae_directions=sae_directions
        )
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("GLIMMER_ARCHETYPES_SUMMARY", "base_prompted", json.dumps(payload["arms"]["base_prompted"]["summary"]), flush=True)

    if args.steer_strength > 0.0:
        steer_arm = f"base_steered_{args.steer_strength}"
        payload["arms"][steer_arm] = evaluate_arm(
            steer_arm,
            base,
            tokenizer,
            seeds,
            include_direction=False,
            sae=sae,
            sae_directions=sae_directions,
            steer_strength=args.steer_strength,
            steer_layer=args.sae_layer,
        )
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("GLIMMER_ARCHETYPES_SUMMARY", steer_arm, json.dumps(payload["arms"][steer_arm]["summary"]), flush=True)

    model = PeftModel.from_pretrained(base, target["path"]).eval()
    payload["arms"]["adapter_archetypes"] = evaluate_arm(
        "adapter", model, tokenizer, seeds, include_direction=False, sae=sae, sae_directions=sae_directions
    )
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("GLIMMER_ARCHETYPES_SUMMARY", "adapter_archetypes", json.dumps(payload["arms"]["adapter_archetypes"]["summary"]), flush=True)


if __name__ == "__main__":
    main()
