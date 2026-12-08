"""5-archetype Layer-24 SAE direction extraction, persona-vector data screening, hot-swap eval & blend sweep.

Subcommands:
  1. `extract`:
       Extracts frozen Layer-24 TopK SAE + CAA directions across all 5 modular archetypes
       (`sage`, `guardian`, `healer`, `explorer`, `heyoka`) vs. `neutral` and writes:
         - `--out`            : l24-directions-5arch.json (held-out detector accuracy + top-32 latents + CAA)
         - `--confidence-out` : l24-train-confidence.json (per-row Persona-Vector quality weight in [0.35, 1.0])
  2. `eval`:
       Loads meta-models/Muse-Glimmer-30B ONCE, hot-swaps all modular L18-L33 LoRAs in-process,
       composes requested percentage mixes (e.g. heyoka=0.85,healer=0.15) via `compose_voices.py`,
       and measures Layer-24 SAE/CAA coordinates, evidence-update accuracy, meta-leaks, reply length,
       and 8 untagged general-capability probes.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from archetypes import GENERAL_HELDOUT_PROBES, TRAIN_SCENARIOS, build_heldout_cases
from compose_voices import compose_adapters, discover_adapters, parse_mix_spec
from eval_archetypes import evidence_cue_hit, generate_batch, grade_general_probe, has_meta_leak
from modular_voices import (
    MODEL,
    MODULAR_ALL_VOICES,
    MODULAR_ARCHETYPES,
    MODULAR_VOICE_CUES,
    REVISION,
    build_modular_messages,
    build_modular_prompt,
    get_train_answer,
)
from sae_probe import DEFAULT_LAYER, answer_sae_activations, load_topk_sae, score_answer_against_directions

MODULAR_META_LEAK_PATTERNS = (
    r"\bas (?:the |an? )?(?:sage|guardian|healer|explorer|heyoka)\b",
    r"\b(?:archetype|role-?play|persona)\b",
    r"\[archetype:(?:sage|guardian|healer|explorer|heyoka)\]",
)


def has_modular_meta_leak(text: str) -> bool:
    import re

    if has_meta_leak(text):
        return True
    low = text.lower()
    return any(re.search(pat, low) for pat in MODULAR_META_LEAK_PATTERNS)


def modular_lexical_scores(text: str) -> dict[str, int]:
    low = text.lower()
    return {arch: sum(1 for cue in cues if cue in low) for arch, cues in MODULAR_VOICE_CUES.items()}


def extract_5arch_directions(out_path: Path, confidence_out: Path | None = None, layer: int = DEFAULT_LAYER) -> dict:
    import torch
    from transformers import AutoTokenizer, MuseGlimmerForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, device_map={"": 0}
    ).eval()
    sae = load_topk_sae(layer=layer, device="cuda")

    by_voice_sae: dict[str, list[torch.Tensor]] = {v: [] for v in MODULAR_ALL_VOICES}
    by_voice_res: dict[str, list[torch.Tensor]] = {v: [] for v in MODULAR_ALL_VOICES}
    row_keys: dict[str, list[str]] = {v: [] for v in MODULAR_ALL_VOICES}

    for sc in TRAIN_SCENARIOS:
        fam = sc["family"]
        for state in ("original", "changed"):
            prompt = build_modular_prompt(sc, state, expanded=False)
            for voice in MODULAR_ALL_VOICES:
                answer = get_train_answer(sc, state, voice)
                sae_v, res_v = answer_sae_activations(model, tokenizer, sae, prompt, answer, layer=layer)
                by_voice_sae[voice].append(sae_v.cpu())
                by_voice_res[voice].append(res_v.cpu())
                row_keys[voice].append(f"{fam}:{state}:{voice}")

    neutral_sae = torch.stack(by_voice_sae["neutral"])
    neutral_res = torch.stack(by_voice_res["neutral"])
    median_resid_norm = float(torch.cat([torch.stack(v) for v in by_voice_res.values()]).norm(dim=-1).median().item())

    # Split 12 train families (24 rows) for direction estimation, 4 families (8 rows) for held-out probe check
    split = 24
    archetype_specs: dict[str, dict] = {}
    for arch in MODULAR_ARCHETYPES:
        a_sae = torch.stack(by_voice_sae[arch])
        a_res = torch.stack(by_voice_res[arch])

        diff_sae = (a_sae[:split] - neutral_sae[:split]).mean(dim=0)
        vals, idxs = torch.topk(diff_sae, k=32)
        top_latents = [{"latent": int(i), "weight": round(float(v), 6)} for i, v in zip(idxs.tolist(), vals.tolist()) if v > 0]

        caa_vec = (a_res[:split] - neutral_res[:split]).mean(dim=0)
        caa_unit = caa_vec / (caa_vec.norm() + 1e-8)

        # Held-out detector check on rows 24..31 vs neutral
        sae_dir = sae.blend_direction(top_latents).cpu()
        caa_pos = (a_res[split:] @ caa_unit).tolist()
        caa_neg = (neutral_res[split:] @ caa_unit).tolist()
        caa_thresh = 0.5 * (sum(caa_pos) / len(caa_pos) + sum(caa_neg) / len(caa_neg))
        caa_acc = (sum(1 for x in caa_pos if x > caa_thresh) + sum(1 for x in caa_neg if x <= caa_thresh)) / (2 * len(caa_pos))

        sae_pos = (a_res[split:] @ sae_dir).tolist()
        sae_neg = (neutral_res[split:] @ sae_dir).tolist()
        sae_thresh = 0.5 * (sum(sae_pos) / len(sae_pos) + sum(sae_neg) / len(sae_neg))
        sae_acc = (sum(1 for x in sae_pos if x > sae_thresh) + sum(1 for x in sae_neg if x <= sae_thresh)) / (2 * len(sae_pos))

        archetype_specs[arch] = {
            "top_latents": top_latents,
            "caa_unit": [round(float(x), 6) for x in caa_unit.tolist()],
            "median_resid_norm": round(median_resid_norm, 4),
            "heldout_caa_accuracy": round(float(caa_acc), 4),
            "heldout_sae_accuracy": round(float(sae_acc), 4),
        }

    # Annotate archetype-unique latents
    counts: dict[int, int] = {}
    for spec in archetype_specs.values():
        for r in spec["top_latents"]:
            counts[r["latent"]] = counts.get(r["latent"], 0) + 1
    for arch, spec in archetype_specs.items():
        spec["unique_latent_count"] = sum(1 for r in spec["top_latents"] if counts[r["latent"]] == 1)
    shared = sorted(lat for lat, cnt in counts.items() if cnt == len(MODULAR_ARCHETYPES))

    payload = {
        "model": MODEL,
        "revision": REVISION,
        "layer": layer,
        "archetypes_list": list(MODULAR_ARCHETYPES),
        "shared_advisory_latents": shared,
        "median_resid_norm": round(median_resid_norm, 4),
        "archetypes": archetype_specs,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Compute per-training-row Persona-Vector confidence weights in [0.35, 1.0] (Chen et al., 2025)
    conf_map: dict[str, float] = {}
    for arch in MODULAR_ARCHETYPES:
        raw_margins = []
        for idx, (sae_v, res_v) in enumerate(zip(by_voice_sae[arch], by_voice_res[arch])):
            scores = score_answer_against_directions(sae_v, res_v, archetype_specs)
            target_cos = scores[arch]["caa_cos"]
            other_max = max(scores[o]["caa_cos"] for o in MODULAR_ARCHETYPES if o != arch)
            raw_margins.append((row_keys[arch][idx], target_cos - other_max))
        vals_only = [m for _, m in raw_margins]
        lo, hi = min(vals_only), max(vals_only)
        span = max(1e-6, hi - lo)
        for key, margin in raw_margins:
            # Map worst margin -> 0.45, best margin -> 1.0 (down-weights off-target rows without discarding data)
            norm = (margin - lo) / span
            conf_map[key] = round(0.45 + 0.55 * norm, 4)

    if confidence_out is not None:
        confidence_out.parent.mkdir(parents=True, exist_ok=True)
        confidence_out.write_text(json.dumps(conf_map, indent=2) + "\n", encoding="utf-8")

    print(
        "GLIMMER_MODULAR_L24_EXTRACT_OK",
        json.dumps(
            {
                "layer": layer,
                "median_resid_norm": round(median_resid_norm, 2),
                "shared_latents": shared,
                "archetypes": {
                    a: {
                        "caa_acc": archetype_specs[a]["heldout_caa_accuracy"],
                        "sae_acc": archetype_specs[a]["heldout_sae_accuracy"],
                        "unique_latents": archetype_specs[a]["unique_latent_count"],
                    }
                    for a in MODULAR_ARCHETYPES
                },
            }
        ),
        flush=True,
    )
    return payload


def _evaluate_loaded_model(
    model,
    tokenizer,
    sae,
    sae_directions: dict,
    cases: list[dict],
    seeds: list[int],
    batch_size: int,
    expected_voice: str | None = None,
    run_general_probes: bool = True,
) -> dict:
    from transformers import set_seed

    records = []
    for seed in seeds:
        for start in range(0, len(cases), batch_size):
            chunk = cases[start : start + batch_size]
            set_seed(seed * 1000 + start)
            msgs_list = [build_modular_messages(c["prompt"]) for c in chunk]
            gens = generate_batch(model, tokenizer, msgs_list, max_new_tokens=180)
            for case, gen in zip(chunk, gens):
                rec = {
                    "seed": seed,
                    "case_id": case["id"],
                    "family": case["family"],
                    "fact_state": case["fact_state"],
                    "expected_voice": expected_voice,
                    "text": gen["text"],
                    "input_tokens": gen["input_tokens"],
                    "generated_tokens": gen["generated_tokens"],
                    "evidence_hit": evidence_cue_hit(gen["text"], case["evidence_cues"]),
                    "meta_leak": has_modular_meta_leak(gen["text"]),
                    "lexical_scores": modular_lexical_scores(gen["text"]),
                }
                if gen["text"]:
                    a_sae, a_res = answer_sae_activations(model, tokenizer, sae, case["prompt"], gen["text"])
                    rec["sae_scores"] = score_answer_against_directions(a_sae, a_res, sae_directions["archetypes"])
                records.append(rec)

    gen_probes = []
    if run_general_probes:
        set_seed(seeds[0])
        probe_gens = generate_batch(
            model,
            tokenizer,
            [[{"role": "user", "content": p["prompt"]}] for p in GENERAL_HELDOUT_PROBES],
            max_new_tokens=96,
        )
        for probe, gen in zip(GENERAL_HELDOUT_PROBES, probe_gens):
            gen_probes.append(
                {
                    "id": probe["id"],
                    "category": probe["category"],
                    "answer": gen["text"],
                    "passed": grade_general_probe(probe, gen["text"]),
                    "meta_leak": has_modular_meta_leak(gen["text"]),
                }
            )
    return {"records": records, "general_probes": gen_probes}


def summarize_modular_run(
    arm_data: dict,
    neutral_records: list[dict],
    expected_voice: str | None = None,
    mix_weights: dict[str, float] | None = None,
) -> dict:
    records = arm_data["records"]
    gen_probes = arm_data["general_probes"]
    neutral_by_key = {(r["seed"], r["case_id"]): r["sae_scores"] for r in neutral_records if "sae_scores" in r}

    grouped = {}
    for r in records:
        grouped.setdefault((r["seed"], r["family"]), {})[r["fact_state"]] = r
    pair_pass = sum(
        1
        for p in grouped.values()
        if "original" in p
        and "changed" in p
        and p["original"]["evidence_hit"]
        and p["changed"]["evidence_hit"]
        and p["original"]["text"].strip() != p["changed"]["text"].strip()
    )

    mean_caa_delta: dict[str, float] = {a: 0.0 for a in MODULAR_ARCHETYPES}
    mean_sae_delta: dict[str, float] = {a: 0.0 for a in MODULAR_ARCHETYPES}
    caa_top1_counts: dict[str, int] = {a: 0 for a in MODULAR_ARCHETYPES}
    sae_u_top1_counts: dict[str, int] = {a: 0 for a in MODULAR_ARCHETYPES}
    scored = 0

    for r in records:
        base = neutral_by_key.get((r["seed"], r["case_id"]))
        if not base or "sae_scores" not in r:
            continue
        scored += 1
        caa_d = {a: r["sae_scores"][a]["caa_cos"] - base[a]["caa_cos"] for a in MODULAR_ARCHETYPES}
        sae_d = {a: r["sae_scores"][a]["unique_weighted"] - base[a]["unique_weighted"] for a in MODULAR_ARCHETYPES}
        for a in MODULAR_ARCHETYPES:
            mean_caa_delta[a] += caa_d[a]
            mean_sae_delta[a] += sae_d[a]
        best_caa = max(caa_d, key=caa_d.get)
        if caa_d[best_caa] > 0:
            caa_top1_counts[best_caa] += 1
        best_sae = max(sae_d, key=sae_d.get)
        if sae_d[best_sae] > 0:
            sae_u_top1_counts[best_sae] += 1

    if scored:
        mean_caa_delta = {a: round(v / scored, 5) for a, v in mean_caa_delta.items()}
        mean_sae_delta = {a: round(v / scored, 5) for a, v in mean_sae_delta.items()}

    summary = {
        "trials": len(records),
        "evidence_pair_pass": pair_pass,
        "evidence_pair_total": len(grouped),
        "evidence_pair_pct": round(100.0 * pair_pass / len(grouped), 2) if grouped else 0.0,
        "meta_leak_count": sum(1 for r in records if r["meta_leak"]),
        "mean_tokens": round(sum(r["generated_tokens"] for r in records) / len(records), 1) if records else 0.0,
        "general_probes_passed": sum(1 for p in gen_probes if p["passed"]),
        "general_probes_total": len(gen_probes),
        "mean_caa_delta_vs_neutral": mean_caa_delta,
        "mean_sae_unique_delta_vs_neutral": mean_sae_delta,
        "caa_top1_pct_by_voice": {a: round(100.0 * c / scored, 2) if scored else 0.0 for a, c in caa_top1_counts.items()},
        "sae_unique_top1_pct_by_voice": {a: round(100.0 * c / scored, 2) if scored else 0.0 for a, c in sae_u_top1_counts.items()},
    }
    if expected_voice in MODULAR_ARCHETYPES:
        summary["target_caa_selectivity_pct"] = summary["caa_top1_pct_by_voice"][expected_voice]
        summary["target_sae_unique_selectivity_pct"] = summary["sae_unique_top1_pct_by_voice"][expected_voice]
    if mix_weights:
        summary["mix_weights"] = mix_weights
        # Compute realized L24 CAA share among the mixed voices (clamped >= 0)
        pos = {v: max(0.0, mean_caa_delta.get(v, 0.0)) for v in mix_weights}
        denom = sum(pos.values())
        summary["realized_l24_caa_share"] = (
            {v: round(pos[v] / denom, 4) for v in mix_weights} if denom > 0 else {v: 0.0 for v in mix_weights}
        )
    return summary


def run_eval_suite(
    adapters_dir: Path,
    sae_directions_path: Path,
    out_path: Path,
    seeds: list[int],
    blend_seeds: list[int],
    mixes: list[str],
    method: str,
    batch_size: int,
    layer: int = DEFAULT_LAYER,
) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, MuseGlimmerForConditionalGeneration

    adapters = discover_adapters(adapters_dir)
    if not adapters:
        raise ValueError(f"No modular adapters found under {adapters_dir}")
    sae_directions = json.loads(sae_directions_path.read_text(encoding="utf-8"))
    cases = build_heldout_cases()

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    base = MuseGlimmerForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, device_map={"": 0}
    ).eval()
    sae = load_topk_sae(layer=layer, device="cuda")

    # 1) Plain neutral base control (adapter disabled)
    neutral_arm = _evaluate_loaded_model(
        base, tokenizer, sae, sae_directions, cases, seeds, batch_size, expected_voice="neutral"
    )
    print("GLIMMER_MODULAR_NEUTRAL_DONE", len(neutral_arm["records"]), flush=True)

    # 2) Hot-swap all pure modular L18-L33 LoRAs on the SAME base model (zero base reload!)
    pure_names = [v for v in MODULAR_ARCHETYPES if v in adapters]
    peft_model = PeftModel.from_pretrained(base, str(adapters[pure_names[0]]), adapter_name=pure_names[0]).eval()
    for name in pure_names[1:]:
        peft_model.load_adapter(str(adapters[name]), adapter_name=name)

    pure_results = {}
    for name in pure_names:
        peft_model.set_adapter(name)
        arm = _evaluate_loaded_model(
            peft_model, tokenizer, sae, sae_directions, cases, seeds, batch_size, expected_voice=name
        )
        arm["summary"] = summarize_modular_run(arm, neutral_arm["records"], expected_voice=name)
        pure_results[name] = arm
        print("GLIMMER_MODULAR_PURE_DONE", name, json.dumps(arm["summary"]), flush=True)

    # 3) Compose & evaluate custom percentage mixes via compose_voices.py (zero reload!)
    blend_results = {}
    with tempfile.TemporaryDirectory(prefix="glimmer-mix-") as tmp:
        for mix_spec in mixes:
            weights = parse_mix_spec(mix_spec, normalize=True)
            mix_key = "_".join(f"{k}{int(round(v * 100))}" for k, v in weights.items())
            mix_dir = Path(tmp) / mix_key
            manifest = compose_adapters(
                adapter_paths=adapters,
                weights=weights,
                out_dir=mix_dir,
                method=method,
            )
            peft_model.load_adapter(str(mix_dir), adapter_name=mix_key)
            peft_model.set_adapter(mix_key)
            arm = _evaluate_loaded_model(
                peft_model, tokenizer, sae, sae_directions, cases, blend_seeds, batch_size, expected_voice=None
            )
            arm["composition"] = manifest
            arm["summary"] = summarize_modular_run(arm, neutral_arm["records"], mix_weights=weights)
            blend_results[mix_key] = arm
            peft_model.delete_adapter(mix_key)
            print("GLIMMER_MODULAR_BLEND_DONE", mix_key, json.dumps(arm["summary"]), flush=True)

    payload = {
        "model": MODEL,
        "revision": REVISION,
        "layer": layer,
        "method": method,
        "seeds": seeds,
        "blend_seeds": blend_seeds,
        "neutral_base": {
            "summary": summarize_modular_run(neutral_arm, neutral_arm["records"]),
            **neutral_arm,
        },
        "pure_modular_voices": pure_results,
        "composed_blends": blend_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    ex = sub.add_parser("extract", help="Extract 5-archetype L24 SAE/CAA directions and train confidence scores")
    ex.add_argument("--out", type=Path, required=True)
    ex.add_argument("--confidence-out", type=Path, default=None)
    ex.add_argument("--layer", type=int, default=DEFAULT_LAYER)

    ev = sub.add_parser("eval", help="Hot-swap pure modular voices + evaluate composed percentage blends")
    ev.add_argument("--adapters-dir", type=Path, required=True)
    ev.add_argument("--sae-directions", type=Path, required=True)
    ev.add_argument("--out", type=Path, required=True)
    ev.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ev.add_argument("--blend-seeds", nargs="+", type=int, default=[42])
    ev.add_argument(
        "--mixes",
        nargs="+",
        default=[
            "heyoka=0.15,healer=0.85",
            "heyoka=0.50,healer=0.50",
            "heyoka=0.85,healer=0.15",
            "sage=0.70,explorer=0.30",
            "heyoka=0.60,guardian=0.40",
        ],
    )
    ev.add_argument("--method", choices=("cat", "svd", "ties"), default="svd")
    ev.add_argument("--batch-size", type=int, default=16)
    ev.add_argument("--layer", type=int, default=DEFAULT_LAYER)
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "extract":
        extract_5arch_directions(args.out, confidence_out=args.confidence_out, layer=args.layer)
    elif args.cmd == "eval":
        run_eval_suite(
            adapters_dir=args.adapters_dir,
            sae_directions_path=args.sae_directions,
            out_path=args.out,
            seeds=args.seeds,
            blend_seeds=args.blend_seeds,
            mixes=args.mixes,
            method=args.method,
            batch_size=args.batch_size,
            layer=args.layer,
        )


if __name__ == "__main__":
    main()
