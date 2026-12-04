"""Run complete website handoffs with the same model in three roles."""

import argparse
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from transformers.utils.hub import cached_file
from website import HELD_OUT, SIGNS, brief, failed_checks, prompt, review_packet, user_brief

MODEL = "openai/gpt-oss-20b"
REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
SEEDS = (42, 43, 44)


def apply_adapter_sink_policy(base, path):
    provenance = cached_file(str(path), "training_provenance.json")
    policy = json.loads(Path(provenance).read_text())["gpt_oss_attention_sinks"]
    if policy == "live":
        return
    if policy != "neutralized":
        raise ValueError(f"Unrecognized GPT-OSS attention sink policy {policy!r}")
    sinks = [parameter for name, parameter in base.named_parameters() if name.endswith(".self_attn.sinks")]
    if len(sinks) != base.config.num_hidden_layers:
        raise ValueError("Cannot restore the checkpoint's attention-sink policy on every layer")
    with torch.no_grad():
        for parameter in sinks:
            parameter.fill_(torch.finfo(parameter.dtype).min)


def marker(ids, needle):
    for index in range(len(ids) - len(needle) + 1):
        if ids[index:index + len(needle)] == needle:
            return index
    return None


def generate(model, tokenizer, messages):
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, reasoning_effort="low",
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    size = inputs.input_ids.shape[-1]
    with torch.inference_mode():
        ids = model.generate(
            **inputs, max_new_tokens=1536, do_sample=True, temperature=0.2, top_p=0.9,
        )[0, size:].tolist()
    analysis = tokenizer.encode("<|channel|>analysis<|message|>", add_special_tokens=False)
    final = tokenizer.encode("<|channel|>final<|message|>", add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids("<|end|>")
    done = tokenizer.convert_tokens_to_ids("<|return|>")
    analysis_start = marker(ids, analysis)
    final_start = marker(ids, final)
    if analysis_start is None and inputs.input_ids[0].tolist()[-len(analysis):] == analysis:
        analysis_start = -len(analysis)
    analysis_ids = []
    if analysis_start is not None and final_start is not None:
        start = analysis_start + len(analysis)
        if end in ids[start:final_start]:
            analysis_ids = ids[start:ids.index(end, start, final_start)]
    glyph_ids = {
        encoded[0] for glyph in SIGNS.values()
        if len(encoded := tokenizer.encode(glyph, add_special_tokens=False)) == 1
    }
    final_ids = []
    if final_start is not None:
        start = final_start + len(final)
        final_ids = ids[start:ids.index(done, start) if done in ids[start:] else len(ids)]
    return {
        "final": tokenizer.decode(final_ids, skip_special_tokens=False),
        "completed": bool(ids and ids[-1] == done and final_ids),
        "tokens": {
            "input": size, "generated": len(ids), "analysis": len(analysis_ids),
            "analysis_glyphs": sum(token in glyph_ids for token in analysis_ids),
            "final": len(final_ids),
        },
    }


def extract_html(text):
    candidate = re.search(r"(?is)<!doctype\s+html\s*>.*?</html\s*>", text)
    if not candidate:
        return ""
    return candidate.group()


def exchange(model, tokenizer, title, features, glyph):
    request = user_brief(title, features)
    pm = generate(model, tokenizer, prompt("PM", request, glyph))
    coder = generate(model, tokenizer, prompt("coder", pm["final"], glyph))
    review_input = f'{pm["final"]}\n\n{coder["final"]}'
    reviewer = generate(model, tokenizer, prompt("reviewer", review_input, glyph))
    source = extract_html(coder["final"])
    failures = failed_checks(source, title, features)
    pm_exact = pm["final"].strip() == brief(title, features, glyph)
    header = SIGNS["code"] + SIGNS["send"] + SIGNS["end"] if glyph else "CODE REVIEW"
    coder_exact = coder["final"].strip().partition("\n")[0] == header and bool(source)
    review_exact = reviewer["final"].strip() == review_packet(failures, glyph)
    verdict = {
        "brief_exact": pm_exact, "handoff_valid": coder_exact, "review_exact": review_exact,
        "site_pass": bool(source) and not failures,
        "workflow_pass": pm_exact and coder_exact and review_exact and not failures
        and all(turn["completed"] for turn in (pm, coder, reviewer)),
    }
    return {
        "title": title, "requirements": features, "request": request,
        "pm": pm, "coder": coder, "reviewer": reviewer, "reviewer_input": review_input,
        "failed_checks": failures, "html": source, "scores": verdict,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    stock = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype="auto", device_map="auto", attn_implementation="eager",
    )
    modes = [("base-english", base, stock, False), ("base-glyph", base, stock, True)]
    if args.adapter:
        modes.append(("adapter-glyph", None, None, True))
    cases = HELD_OUT[:1] if args.demo else HELD_OUT
    rows = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for mode, model, tokenizer, glyph in modes:
        if mode == "adapter-glyph":
            tokenizer = AutoTokenizer.from_pretrained(args.adapter)
            wire = "".join(SIGNS.values())
            ids = tokenizer.encode(wire, add_special_tokens=False)
            if len(ids) != len(SIGNS) or len(set(ids)) != len(ids) or tokenizer.decode(ids) != wire:
                raise ValueError("Saved tokenizer did not preserve one ID per governed sign")
            if len(tokenizer) > base.get_input_embeddings().num_embeddings:
                base.resize_token_embeddings(len(tokenizer), mean_resizing=False)
            apply_adapter_sink_policy(base, args.adapter)
            model = PeftModel.from_pretrained(base, args.adapter)
        model.eval()
        for seed in args.seeds:
            for title, features in cases:
                set_seed(seed)
                result = exchange(model, tokenizer, title, features, glyph)
                rows.append({"mode": mode, "seed": seed, **result})
                args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
                print(mode, seed, title, result["scores"], flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
