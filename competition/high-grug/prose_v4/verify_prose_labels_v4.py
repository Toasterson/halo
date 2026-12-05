"""Check the pinned public image's actual labels for High Grug v0.4 before training."""

import json
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from corpus_v4 import PROMPTS
from halo.data.completion_spans import PADDED_SPAN_POLICY, build_training_labels, resolve_span_bounds
from halo.data.turn_markers import resolve_eos_token_ids
from halo_prose_v4 import verify_ids


def check(recipe_path):
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    model, revision = recipe["model_name_or_path"], recipe["model_revision"]
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    config = AutoConfig.from_pretrained(model, revision=revision)
    generation = GenerationConfig.from_pretrained(model, revision=revision)
    tokenizer.add_special_tokens(
        {"additional_special_tokens": recipe["added_special_tokens"]},
        replace_extra_special_tokens=False,
    )
    glyph_ids = verify_ids(tokenizer, recipe["added_special_tokens"])
    tokenizer.chat_template = Path(recipe["chat_template"]).read_text(encoding="utf-8")
    eos = resolve_eos_token_ids(tokenizer, config, generation)
    marker = recipe["assistant_message_template"]
    bounds = resolve_span_bounds(tokenizer, marker, eos)
    rows = [json.loads(line) for line in Path(recipe["dataset"][0]).read_text(encoding="utf-8").splitlines()]
    analysis = "<|start|>assistant<|channel|>analysis<|message|>"
    final = "<|start|>assistant<|channel|>final<|message|>"
    maximum = 0
    checked = set()
    for row in rows:
        dialogue = row["messages"]
        rendered = tokenizer.apply_chat_template(dialogue, tokenize=False, reasoning_effort=row["effort"])
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        maximum = max(maximum, len(ids))
        if len(ids) > recipe["max_length"]:
            raise ValueError("A training row would be truncated")
        role = dialogue[0]["content"].splitlines()[-1]
        if role in checked or role not in PROMPTS.values():
            continue
        labels = build_training_labels(
            torch.tensor([ids]), tokenizer, marker, train_on_completions_only=True,
            eos_token_ids=eos, span_policy=PADDED_SPAN_POLICY, span_bounds=bounds,
        )[0].tolist()
        for boundary, target in ((analysis, dialogue[-1]["thinking"]), (final, dialogue[-1]["content"])):
            start = len(tokenizer.encode(rendered.partition(boundary)[0] + boundary, add_special_tokens=False))
            expected = tokenizer.encode(target, add_special_tokens=False)
            if labels[start:start + len(expected)] != expected or ids[start:start + len(expected)] != expected:
                raise ValueError("Prompt rendering or the Halo loss mask changed a target token")
        if labels[-1] != tokenizer.convert_tokens_to_ids("<|return|>"):
            raise ValueError("The final stop token is not supervised")
        checked.add(role)
    if checked != set(PROMPTS.values()):
        raise ValueError("Training label probes missed a conversational role")
    print("HIGH_GRUG_PROSE_V4_LABELS_OK", len(checked), len(glyph_ids), maximum, flush=True)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
