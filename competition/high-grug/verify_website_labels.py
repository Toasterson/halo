"""Require supervised GPT-OSS analysis and final tokens before training."""

import json
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.data.completion_spans import (
    PADDED_SPAN_POLICY,
    build_training_labels,
    resolve_span_bounds,
)
from halo.data.turn_markers import resolve_eos_token_ids


def check_labels(recipe_path):
    recipe = json.loads(recipe_path.read_text())
    model = recipe["model_name_or_path"]
    options = {"revision": recipe["model_revision"]}
    tokenizer = AutoTokenizer.from_pretrained(model, **options)
    config = AutoConfig.from_pretrained(model, **options)
    generation = GenerationConfig.from_pretrained(model, **options)
    tokenizer.add_special_tokens(
        {"additional_special_tokens": recipe["added_special_tokens"]},
        replace_extra_special_tokens=False,
    )
    tokenizer.chat_template = Path(recipe["chat_template"]).read_text()
    eos = resolve_eos_token_ids(tokenizer, config, generation)
    marker = recipe["assistant_message_template"]
    bounds = resolve_span_bounds(tokenizer, marker, eos)
    rows = [json.loads(line) for line in Path(recipe["dataset"][0]).read_text().splitlines()]
    prefix = "<|start|>assistant<|channel|>analysis<|message|>"
    finalizer = "<|start|>assistant<|channel|>final<|message|>"
    analysis_count = 0
    for role in ("PM", "coder", "reviewer"):
        row = next(row for row in rows if f"Your role is {role}." in row["messages"][0]["content"])
        assistant = row["messages"][-1]
        text = tokenizer.apply_chat_template(row["messages"], tokenize=False, reasoning_effort=row["effort"])
        offsets = [
            len(tokenizer.encode(text.partition(boundary)[0] + boundary, add_special_tokens=False))
            for boundary in (prefix, finalizer)
        ]
        ids = tokenizer.encode(text, add_special_tokens=False)
        labels = build_training_labels(
            torch.tensor([ids]), tokenizer, marker, train_on_completions_only=True,
            eos_token_ids=eos, span_policy=PADDED_SPAN_POLICY, span_bounds=bounds,
        )[0].tolist()
        for start, content in zip(offsets, (assistant["thinking"], assistant["content"]), strict=True):
            if labels[start] != ids[start] or ids[start] == -100:
                raise ValueError(f"{role} loses the first analysis or final content token")
            if tokenizer.decode(ids[start:start + len(tokenizer.encode(content, add_special_tokens=False))],
                                skip_special_tokens=False) != content:
                raise ValueError(f"{role} training content changed during tokenization")
        analysis_ids = tokenizer.encode(assistant["thinking"], add_special_tokens=False)
        if labels[offsets[0]:offsets[0] + len(analysis_ids)] != analysis_ids:
            raise ValueError(f"{role} has unsupervised glyphs")
        analysis_count += len(analysis_ids)
    print("HIGH_GRUG_ANALYSIS_LABELS_OK", analysis_count, "glyph positions", flush=True)  # noqa: T201


if __name__ == "__main__":
    check_labels(Path(sys.argv[1]))
