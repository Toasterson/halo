"""Score one shard of held-out positional traces with one shared adapter."""

import argparse
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from reasoning_data import AUTHOR, REVIEWER


MODEL = "openai/gpt-oss-20b"
REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
FINAL = "<|channel|>final<|message|>"


def prompts(rows, role):
    for row in rows:
        if role == "author" and row["error"] == "none":
            yield (AUTHOR, row["facts"], row["author"])
        if role == "reviewer":
            yield (REVIEWER, row["facts"] + "\nCandidate:\n" + row["candidate"], row["reviewer"])


@torch.inference_mode()
def generate(model, tokenizer, system, user):
    inputs = tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=True, add_generation_prompt=True, return_dict=True,
        return_tensors="pt", reasoning_effort="low",
    ).to("cuda")
    tokens = model.generate(
        **inputs, max_new_tokens=768, do_sample=True, temperature=0.2, top_p=0.9, use_cache=True,
    )[0, inputs.input_ids.shape[1]:].tolist()
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else eos
    decoded = tokenizer.decode(tokens, skip_special_tokens=False)
    output = ""
    if tokens and tokens[-1] in eos and FINAL in decoded:
        tail = decoded.rsplit(FINAL, 1)[1]
        output = re.split(r"<\|(?:return|end|start|endoftext)\|>", tail, maxsplit=1)[0].strip()
    return {"text": output, "input_tokens": inputs.input_ids.shape[1], "generated_tokens": len(tokens)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heldout", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--role", choices=("author", "reviewer"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("--shard is zero based and must be less than --shards")

    rows = [json.loads(line) for line in args.heldout.read_text(encoding="utf-8").splitlines()]
    selected = list(enumerate(prompts(rows, args.role)))[args.shard::args.shards]
    if not selected:
        parser.error("empty evaluation shard")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype="auto", device_map="auto").eval()
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", buffering=1) as result:
        for index, (system, user, expected) in selected:
            set_seed(args.seed + index)
            with model.disable_adapter():
                prompted = generate(model, tokenizer, system, user)
            set_seed(args.seed + index)
            adapted = generate(model, tokenizer, system, user)
            result.write(json.dumps({
                "role": args.role, "seed": args.seed, "case": index, "prompt": user,
                "expected": expected, "base": prompted, "adapter": adapted,
                "base_exact": prompted["text"] == expected, "adapter_exact": adapted["text"] == expected,
            }) + "\n")


if __name__ == "__main__":
    main()
