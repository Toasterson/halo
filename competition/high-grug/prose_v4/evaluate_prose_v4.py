"""Blind raw-token handoff evaluator for High Grug v0.4 (48 trials across original, novel, and zero-shot Semantic-ID suites).

Judge CLI interface:
  --model <base-id | local-checkpoint | hf-repo-id> --seed <int> --out <json>
Adapter / paired interface:
  --adapter <local-checkpoint | hf-repo-id> [--with-base] --seeds 42 43 44 --out <json>
"""

import argparse
import gc
import hashlib
import json
from pathlib import Path

from corpus_v4 import HELD_OUT, MODEL, PROMPTS, REVISION, encoded_input, messages
from halo_prose_v4 import BASE_VOCAB, DEFAULT_GLYPHS, checkpoint_shape, verify_ids
from prototype_v4 import CONCEPTS, FORMS, MACROS, decode_document, encode_document

PLACEHOLDER = "HG_TRANSPORT_ANCHOR_836671"
WIRE_CONTROLS = tuple(range(199998, BASE_VOCAB))

BASE_DICTIONARY = (
    "High Grug prose v0.4. Heads precede operands, with no spaces outside literals. "
    "An expression is a concept, a classifier+root Semantic ID, a literal, or a head/macro plus its fixed number of operands. "
    "A document begins with its genre, contains ordered clauses, and ends with end. "
    "A literal starts with literal and ends with literal-end; use escape before either reserved "
    "character if it occurs inside the literal. Copy unseen names, numbers, and units verbatim "
    "inside literals without leading spaces. "
    "Concepts: " + "; ".join(f"{glyph}={name}" for name, glyph in CONCEPTS.items())
    + ". Forms and classifiers: "
    + "; ".join(
        f"{glyph}={name}" + (f"/{arity}" if arity is not None else "")
        for name, (glyph, arity) in FORMS.items()
    )
    + ". Super-Glyph macros: "
    + "; ".join(f"{glyph}={name}/{arity}" for name, (glyph, arity) in MACROS.items())
)


def index_of(ids, pattern):
    return next(
        (index for index in range(len(ids) - len(pattern) + 1) if ids[index : index + len(pattern)] == pattern),
        None,
    )


def role_messages(role, payload, with_dictionary=False):
    if not with_dictionary:
        return messages(role, payload)
    return [
        {"role": "system", "content": f"{BASE_DICTIONARY}\n{PROMPTS[role]}"},
        {"role": "user", "content": payload},
    ]


def prefix(tokenizer, role, text, with_dictionary=False):
    rendered = tokenizer.apply_chat_template(
        role_messages(role, text, with_dictionary=with_dictionary),
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="low",
    )
    return tokenizer.encode(rendered, add_special_tokens=False)


def receiver_ids(tokenizer, role, packet, expected_fingerprint, with_dictionary=False):
    if packet["fingerprint"] != expected_fingerprint:
        raise ValueError("Sender and receiver tokenizer fingerprints differ")
    payload = packet["ids"]
    if not payload or any(token < 0 or token >= len(tokenizer) or token in WIRE_CONTROLS for token in payload):
        raise ValueError("Missing payload or disallowed Harmony ID in packet")
    frame = prefix(tokenizer, role, PLACEHOLDER, with_dictionary=with_dictionary)
    anchor = tokenizer.encode(PLACEHOLDER, add_special_tokens=False)
    index = index_of(frame, anchor)
    if index is None or index_of(frame[index + len(anchor) :], anchor) is not None:
        raise ValueError("The Harmony user payload has no unique token boundary")
    framed = frame[:index] + payload + frame[index + len(anchor) :]
    if framed[index : index + len(payload)] != payload:
        raise ValueError("The receiver input changed the payload token array")
    return framed, index


def generate(model, tokenizer, prompt_ids, glyph_ids):
    import torch

    ids = torch.tensor([prompt_ids], device=model.device)
    with torch.inference_mode():
        output = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=512,
            do_sample=True, temperature=0.2, top_p=0.9,
        )[0, ids.shape[1] :].tolist()
    opening = tokenizer.encode("<|channel|>final<|message|>", add_special_tokens=False)
    analysis = tokenizer.encode("<|channel|>analysis<|message|>", add_special_tokens=False)
    start = index_of(output, opening)
    analysis_start = index_of(output, analysis)
    end = tokenizer.convert_tokens_to_ids("<|return|>")
    end_analysis = tokenizer.convert_tokens_to_ids("<|end|>")
    measured = []
    if start is not None and analysis_start is not None:
        a = analysis_start + len(analysis)
        if end_analysis in output[a:start]:
            measured = output[a : output.index(end_analysis, a, start)]
    final_ids = []
    if start is not None:
        start += len(opening)
        final_ids = output[start : output.index(end, start)] if end in output[start:] else output[start:]
    return {
        "text": tokenizer.decode(final_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
        "ids": final_ids,
        "complete": bool(output and output[-1] == end and final_ids),
        "input_tokens": len(prompt_ids),
        "generated_tokens": len(output),
        "analysis_tokens": len(measured),
        "analysis_glyphs": sum(token in glyph_ids for token in measured),
    }


def check_wire(text):
    try:
        return decode_document(text)
    except (ValueError, TypeError):
        return None


def compare_tree(left, right):
    return json.dumps(left, ensure_ascii=False) == json.dumps(right, ensure_ascii=False)


def verify_reloaded_weights(model, checkpoint, expected_ids):
    import torch
    from safetensors import safe_open

    with safe_open(checkpoint / "adapter_model.safetensors", framework="pt", device="cpu") as stored:
        for name, layer in (("embed_tokens", model.get_input_embeddings()), ("lm_head", model.get_output_embeddings())):
            key = next(key for key in stored.keys() if key.endswith(f".{name}.weight"))
            weight = stored.get_slice(key)
            active = layer.weight
            if active.device.type != "cuda":
                raise ValueError(f"Active {name} matrix did not load onto the H200")
            for token in (0, expected_ids[0], expected_ids[-1]):
                expected = weight[token : token + 1].to(dtype=active.dtype)
                if not torch.equal(active[token : token + 1].detach().cpu(), expected):
                    raise ValueError(f"Active {name} row {token} differs from the saved adapter")


def handoff(model, tokenizer, stock, glyph_ids, fingerprint, row, with_dictionary=False):
    source = encoded_input(row["genre"], row["prose"])
    sent = generate(model, tokenizer, prefix(tokenizer, "encode", source, with_dictionary=with_dictionary), glyph_ids)
    packet = {"fingerprint": fingerprint, "ids": sent["ids"]}
    expected = (row["genre"], row["clauses"])
    wire_struct = check_wire(sent["text"])
    canonical_v4 = encode_document(*expected, use_macros=True)
    result = {
        "suite": row["suite"], "title": row["title"], "prose": row["prose"], "expected": expected,
        "concise_english": row["concise"], "encode": sent,
        "verified_wire_structure": wire_struct,
        "packet_canonical": sent["complete"] and sent["text"] == canonical_v4,
        "packet_meaning": sent["complete"] and compare_tree(wire_struct, expected),
        "model_reader_exact": False, "reader_matches_packet": False,
        "glyph_reply_exact": False, "transport_exact": False,
        "english_tokens": len(stock.encode(row["prose"], add_special_tokens=False)),
        "concise_english_tokens": len(stock.encode(row["concise"], add_special_tokens=False)),
    }
    try:
        read_ids, read_pos = receiver_ids(tokenizer, "read", packet, fingerprint, with_dictionary=with_dictionary)
        reply_ids, reply_pos = receiver_ids(tokenizer, "reply", packet, fingerprint, with_dictionary=with_dictionary)
    except ValueError as error:
        result["transport_error"] = str(error)
        return result
    result.update({"transport_exact": True, "reader_payload_start": read_pos, "reply_payload_start": reply_pos})
    result["read"] = generate(model, tokenizer, read_ids, glyph_ids)
    result["reply"] = generate(model, tokenizer, reply_ids, glyph_ids)
    try:
        recovered = json.loads(result["read"]["text"])
        rec_pair = (recovered.get("genre"), recovered.get("clauses"))
        result["model_reader_exact"] = bool(
            result["read"]["complete"] and isinstance(recovered, dict) and compare_tree(rec_pair, expected)
        )
        result["reader_matches_packet"] = bool(
            result["read"]["complete"] and isinstance(recovered, dict)
            and wire_struct is not None and compare_tree(rec_pair, wire_struct)
        )
    except (ValueError, TypeError):
        pass
    result["glyph_reply_exact"] = bool(
        result["reply"]["complete"]
        and compare_tree(check_wire(result["reply"]["text"]), (row["genre"], row["clauses"][-1:]))
    )
    return result


def english_probes(model, tokenizer, glyph_ids):
    prompts = (
        ("What is 17 plus 25?", "42"),
        ("What is the capital of France?", "Paris"),
        ("Convert 3 hours into minutes.", "180"),
    )
    out = []
    for question, needle in prompts:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True, reasoning_effort="low"
        )
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        gen = generate(model, tokenizer, ids, glyph_ids)
        leaked = sum(token in glyph_ids for token in gen["ids"])
        out.append({
            "question": question, "expected_contains": needle, "answer": gen["text"],
            "passed": bool(gen["complete"] and needle.lower() in gen["text"].lower() and leaked == 0),
            "leaked_glyphs": leaked,
        })
    return out


def summarize(cases):
    n = len(cases)
    full = sum(c["transport_exact"] and c["packet_meaning"] and c["model_reader_exact"] and c["glyph_reply_exact"] for c in cases)
    return {
        "trials": n,
        "end_to_end_exact": full,
        "end_to_end_pct": round(100.0 * full / n, 2) if n else 0.0,
        "transport_exact": sum(c["transport_exact"] for c in cases),
        "writer_exact": sum(c["packet_meaning"] for c in cases),
        "writer_canonical": sum(c["packet_canonical"] for c in cases),
        "reader_gold_exact": sum(c["model_reader_exact"] for c in cases),
        "reply_exact": sum(c["glyph_reply_exact"] for c in cases),
        "wire_tokens": sum(len(c["encode"]["ids"]) for c in cases),
        "concise_english_tokens": sum(c["concise_english_tokens"] for c in cases),
        "full_english_tokens": sum(c["english_tokens"] for c in cases),
        "total_pipeline_tokens": sum(
            c[r]["input_tokens"] + c[r]["generated_tokens"]
            for c in cases for r in ("encode", "read", "reply") if r in c
        ),
    }


def summarize_suites(results):
    return {
        "all_48": summarize(results),
        "orig_plus_novel_36": summarize([c for c in results if c["suite"] in ("original", "novel")]),
        "original_18": summarize([c for c in results if c["suite"] == "original"]),
        "novel_18": summarize([c for c in results if c["suite"] == "novel"]),
        "semantic_id_12": summarize([c for c in results if c["suite"] == "semantic_id"]),
    }


def run_arm(name, model, tokenizer, stock, glyph_ids, fingerprint, seeds, with_dictionary):
    from transformers import set_seed

    results = []
    for seed in seeds:
        for row in HELD_OUT:
            set_seed(seed)
            res = handoff(model, tokenizer, stock, glyph_ids, fingerprint, row, with_dictionary=with_dictionary)
            results.append({"seed": seed, **res})
            print(
                f"HIGH_GRUG_V4_{name.upper()}", seed, row["suite"], row["title"],
                {k: res[k] for k in ("packet_canonical", "packet_meaning", "transport_exact", "model_reader_exact", "glyph_reply_exact")},
                "wire=", len(res["encode"]["ids"]), flush=True,
            )
    set_seed(seeds[0])
    probes = english_probes(model, tokenizer, glyph_ids)
    return {"summaries": summarize_suites(results), "english_probes": probes, "cases": results}


def _strip_hub_prefix(spec):
    cleaned = spec.strip().rstrip("/")
    for prefix_str in ("https://huggingface.co/", "http://huggingface.co/"):
        if cleaned.startswith(prefix_str):
            cleaned = cleaned[len(prefix_str) :]
    return cleaned


def _has_expanded_glyphs(checkpoint_dir, glyphs):
    tok_file = checkpoint_dir / "tokenizer.json"
    if not tok_file.exists():
        return False
    tok_data = json.loads(tok_file.read_text(encoding="utf-8"))
    added = {entry.get("content") for entry in tok_data.get("added_tokens", [])}
    return bool(glyphs) and glyphs[0] in added and glyphs[-1] in added


def classify_local_checkpoint(checkpoint_dir, glyphs):
    checkpoint = Path(checkpoint_dir)
    if (checkpoint / "adapter_config.json").exists():
        return "adapter"
    if (checkpoint / "config.json").exists():
        return "merged" if _has_expanded_glyphs(checkpoint, glyphs) else "base"
    raise ValueError(f"Directory {checkpoint} is neither a PEFT adapter nor a Hugging Face model checkpoint")


def parse_model_spec(spec):
    cleaned = _strip_hub_prefix(spec)
    local_path = Path(spec)
    if local_path.is_dir():
        return {"source": "local", "path": local_path, "repo": None, "revision": None}
    repo, _, rev = cleaned.partition("@")
    if repo == MODEL:
        return {"source": "hub_base", "path": None, "repo": MODEL, "revision": rev or REVISION}
    return {"source": "hub", "path": None, "repo": repo, "revision": rev or None}


def resolve_target(spec, glyphs):
    parsed = parse_model_spec(spec)
    if parsed["source"] == "hub_base":
        return {"kind": "base", "model_id": parsed["repo"], "revision": parsed["revision"], "path": None}
    if parsed["source"] == "local":
        checkpoint = parsed["path"]
    else:
        from huggingface_hub import snapshot_download

        checkpoint = Path(snapshot_download(repo_id=parsed["repo"], revision=parsed["revision"]))
    kind = classify_local_checkpoint(checkpoint, glyphs)
    return {"kind": kind, "model_id": spec, "revision": parsed["revision"], "path": checkpoint}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=str,
        help="Single-model evaluation target: stock base ('openai/gpt-oss-20b'), local checkpoint directory, or Hugging Face Hub repo ID (adapter or merged).",
    )
    parser.add_argument("--adapter", type=str, help="Trained High Grug v0.4 adapter (local path or Hugging Face Hub repo ID)")
    parser.add_argument("--with-base", action="store_true", help="With --adapter, also evaluate stock base with full v0.4 dictionary")
    parser.add_argument("--glyphs", type=Path, default=DEFAULT_GLYPHS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None, help="Evaluate a single seed (judge CLI flag)")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Evaluate multiple seeds (default: 42 43 44)")
    return parser


def resolve_seeds(args, parser):
    if args.seed is not None and args.seeds is not None:
        parser.error("Use either --seed or --seeds, not both")
    if args.seed is not None:
        return [args.seed]
    if args.seeds is not None:
        return list(args.seeds)
    return [42, 43, 44]


def load_trained_v4(target, glyphs):
    from peft import PeftModel
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    checkpoint = target["path"]
    provenance_file = checkpoint / "training_provenance.json"
    if provenance_file.exists():
        provenance = json.loads(provenance_file.read_text(encoding="utf-8"))
        if provenance.get("gpt_oss_attention_sinks") != "live":
            raise ValueError("This run requires live GPT-OSS sinks")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    expected_ids = verify_ids(tokenizer, glyphs)
    glyph_ids = set(expected_ids)
    fingerprint = hashlib.sha256((checkpoint / "tokenizer.json").read_bytes()).hexdigest()

    if target["kind"] == "adapter":
        rows, _ = checkpoint_shape(checkpoint, expected_ids, safe_open)
        base = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, dtype="auto", device_map={"": 0}, attn_implementation="eager"
        )
        base.resize_token_embeddings(rows, mean_resizing=False)
        model = PeftModel.from_pretrained(base, checkpoint).eval()
        verify_reloaded_weights(model, checkpoint, expected_ids)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint, local_files_only=True, dtype="auto", device_map={"": 0}, attn_implementation="eager"
        ).eval()
        rows = model.get_input_embeddings().weight.shape[0]
        if rows <= max(expected_ids) or model.get_output_embeddings().weight.shape[0] != rows:
            raise ValueError(f"Merged checkpoint embedding/lm_head rows ({rows}) do not cover all 5,125 glyph IDs")
    print("HIGH_GRUG_PROSE_V4_RELOAD_OK", rows, len(expected_ids), flush=True)
    return model, tokenizer, glyph_ids, rows, fingerprint


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.model and args.adapter:
        parser.error("Use either --model (single-model eval) or --adapter, not both")
    if not args.model and not args.adapter:
        parser.error("Provide --model or --adapter")
    if args.with_base and not args.adapter:
        parser.error("--with-base requires --adapter")
    seeds = resolve_seeds(args, parser)
    glyphs = json.loads(args.glyphs.read_text(encoding="utf-8"))

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    stock = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    stock_fp = hashlib.sha256(f"{MODEL}@{REVISION}".encode()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.model:
        target = resolve_target(args.model, glyphs)
        if target["kind"] == "base":
            load_src = target["path"] if target["path"] is not None else target["model_id"]
            load_kwargs = {"local_files_only": True} if target["path"] is not None else {"revision": target["revision"]}
            base = AutoModelForCausalLM.from_pretrained(
                load_src, dtype="auto", device_map={"": 0}, attn_implementation="eager", **load_kwargs
            ).eval()
            arm = run_arm("base", base, stock, stock, set(), stock_fp, seeds, with_dictionary=True)
            payload = {
                "model": MODEL, "revision": REVISION, "evaluated_model": args.model, "target_kind": "base",
                "seeds": seeds, **arm,
            }
            args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print("HIGH_GRUG_V4_BASE_SUMMARIES", json.dumps(arm["summaries"]), flush=True)
            return
        model, tokenizer, glyph_ids, rows, fingerprint = load_trained_v4(target, glyphs)
        arm = run_arm("handoff", model, tokenizer, stock, glyph_ids, fingerprint, seeds, with_dictionary=False)
        payload = {
            "model": MODEL, "revision": REVISION, "evaluated_model": args.model, "target_kind": target["kind"],
            "seeds": seeds, "matrix_rows": rows, "tokenizer_sha256": fingerprint, **arm,
        }
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("HIGH_GRUG_V4_SUMMARIES", json.dumps(arm["summaries"]), flush=True)
        return

    payload = {"model": MODEL, "revision": REVISION, "seeds": seeds}
    if args.with_base:
        base = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, dtype="auto", device_map={"": 0}, attn_implementation="eager"
        ).eval()
        base_arm = run_arm("base", base, stock, stock, set(), stock_fp, seeds, with_dictionary=True)
        payload["arms"] = {"base_stock_dict": base_arm}
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("HIGH_GRUG_V4_BASE_SUMMARIES", json.dumps(base_arm["summaries"]), flush=True)
        del base
        gc.collect()
        torch.cuda.empty_cache()

    target = resolve_target(args.adapter, glyphs)
    if target["kind"] == "base":
        raise ValueError(f"--adapter resolved to a base model ({args.adapter}); pass --model instead")
    model, tokenizer, glyph_ids, rows, fingerprint = load_trained_v4(target, glyphs)
    arm = run_arm("handoff", model, tokenizer, stock, glyph_ids, fingerprint, seeds, with_dictionary=False)
    payload["matrix_rows"] = rows
    payload["tokenizer_sha256"] = fingerprint
    if args.with_base:
        payload["arms"]["adapter_hgs_v4"] = arm
    else:
        payload.update(arm)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("HIGH_GRUG_V4_SUMMARIES", json.dumps(arm["summaries"]), flush=True)


if __name__ == "__main__":
    main()
