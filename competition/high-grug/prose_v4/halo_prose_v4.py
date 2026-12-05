"""Prepare and launch the High Grug v0.4 Halo run (Super-Glyph macros + Semantic IDs + asymmetric semantic init)."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

from corpus_v4 import MODEL, REVISION, prepare

BASE_VOCAB = 200019
MARKER = "assistant<|channel|>analysis<|message|>"
HERE = Path(__file__).resolve().parent
DEFAULT_GLYPHS = HERE.parent / "prose" / "glyphs.json"
DEFAULT_TEMPLATE = next(
    (p / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja" for p in HERE.parents
     if (p / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja").exists()),
    None,
)


def build_config(root, template, steps, glyphs):
    return {
        "model_name_or_path": MODEL, "model_revision": REVISION,
        "dataset": [str(root / "train.jsonl")], "test_size": 0.02,
        "conversation_field": "messages", "reasoning_effort_field": "effort",
        "chat_template": str(template), "force_chat_template": True,
        "assistant_message_template": MARKER, "train_on_completions_only": True,
        "added_special_tokens": glyphs,
        "lora_modules_to_save": ["embed_tokens", "lm_head"],
        "reset_sinks": False, "attn_implementation": "eager", "moe_balancing": "aux_loss",
        "model_init_kwargs": {"output_router_logits": True, "router_aux_loss_coef": 0.001},
        "expert_parallel_size": 2, "ep_scope": "node", "ep_lazy_loading": True, "use_grouped_gemm": True,
        "use_peft": True, "lora_r": 32, "lora_alpha": 64,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "max_length": 768, "packing": False, "gradient_checkpointing": False,
        "per_device_train_batch_size": 2, "gradient_accumulation_steps": 4,
        "max_steps": steps, "learning_rate": 0.0001, "warmup_steps": 20, "seed": 42,
        "eval_strategy": "no", "output_dir": str(root / "checkpoints"),
        "save_strategy": "steps", "save_steps": steps, "save_total_limit": 1, "save_only_model": True,
        "logging_steps": 1, "logging_first_step": True, "disable_tqdm": True,
        "report_to": "none", "push_to_hub": False, "remove_unused_columns": False,
        "log_decoded_samples": False, "generate_eval_examples": False,
    }


def write_template(source, destination):
    original = source.read_text(encoding="utf-8")
    plain = '"<|start|>assistant<|message|>" + message.content + "<|return|>"'
    if original.count(plain) != 1:
        raise ValueError("Halo's Harmony template differs from the pinned template")
    shaped = (
        '"<|start|>assistant<|channel|>analysis<|message|><|end|>'
        '<|start|>assistant<|channel|>final<|message|>" + message.content + "<|return|>"'
    )
    destination.write_text(original.replace(plain, shaped), encoding="utf-8")


def verify_ids(tokenizer, glyphs):
    marks = "".join(glyphs)
    ids = tokenizer.encode(marks, add_special_tokens=False)
    if ids != list(range(BASE_VOCAB, BASE_VOCAB + len(marks))):
        raise ValueError("Glyph IDs differ from the released one-to-one allocation")
    if tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != marks:
        raise ValueError("Glyph IDs cannot recover the full inventory")
    return ids


def checkpoint_shape(path, ids, safe_open):
    with safe_open(path / "adapter_model.safetensors", framework="pt", device="cpu") as bundle:
        keys = list(bundle.keys())
        if not any(".lora_" in key for key in keys):
            raise ValueError("Checkpoint is missing attention adapters")
        shapes = []
        for layer in ("embed_tokens", "lm_head"):
            matches = [key for key in keys if key.endswith(f".{layer}.weight")]
            if len(matches) != 1:
                raise ValueError(f"Missing standalone {layer} weights")
            shape = bundle.get_slice(matches[0]).get_shape()
            if shape[0] <= max(ids) or shape[1] != 2880:
                raise ValueError(f"Unexpected {layer} shape: {shape}")
            shapes.append(shape)
        if shapes[0] != shapes[1]:
            raise ValueError("Untied input and output matrices have different shapes")
        return shapes[0]


def verify_checkpoint(path, glyphs):
    from safetensors import safe_open
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    ids = verify_ids(tokenizer, glyphs)
    shape = checkpoint_shape(path, ids, safe_open)
    trainer = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
    losses = [row["loss"] for row in trainer["log_history"] if "loss" in row]
    if not losses or not all(math.isfinite(loss) for loss in losses):
        raise ValueError("Checkpoint training losses are missing or non-finite")
    print("HIGH_GRUG_PROSE_V4_EXPORT_OK", len(ids), shape, len(losses), losses[0], losses[-1], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--glyphs", type=Path, default=DEFAULT_GLYPHS)
    parser.add_argument("--steps", type=int, default=750)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    glyphs = json.loads(args.glyphs.read_text(encoding="utf-8"))
    if len(glyphs) != 5125 or len(set(glyphs)) != len(glyphs) or any(len(glyph) != 1 for glyph in glyphs):
        parser.error("--glyphs must be the pinned ordered inventory of 5,125 single characters")
    if args.verify:
        verify_checkpoint(args.root, glyphs)
        return
    if not args.template or not args.template.exists() or args.steps < 3:
        parser.error("training needs an existing --template and at least three steps")
    root = args.root.resolve()
    prepare(root)
    template = root / "prose-v4-harmony.jinja"
    write_template(args.template, template)
    recipe = root / "prose-v4-sft.yaml"
    config = build_config(root, template, args.steps, glyphs)
    recipe.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not args.prepare_only:
        subprocess.run([sys.executable, str(HERE / "verify_prose_labels_v4.py"), str(recipe)], check=True)
        subprocess.run(
            ["torchrun", "--nproc_per_node=2", str(HERE / "launch_semantic_sft.py"), str(recipe)],
            check=True,
        )
        verify_checkpoint(root / "checkpoints" / f"checkpoint-{args.steps}", glyphs)


if __name__ == "__main__":
    main()
