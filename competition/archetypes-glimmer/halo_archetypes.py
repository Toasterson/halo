"""Prepare, launch, and verify Halo 1.3.0 ft-meta LoRA SFT for Muse Glimmer 30B Jungian archetypes.

Default `--band middle` restricts LoRA to decoder layers 18-33 of 52 (centered on Glimmer Scope's
empirical L21-L27 character-archetype steering peak, ~31% of full-depth LoRA parameters) so early
representation layers (0-17) and late factual/math/tool layers (34-51) remain frozen.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

from archetypes import MODEL, REVISION, prepare

HERE = Path(__file__).resolve().parent
REPO_ROOT = next(
    (
        p
        for p in HERE.parents
        if (p / "scripts" / "training" / "sft.py").exists() and (p / "halo").is_dir()
    ),
    None,
)
DEFAULT_TEMPLATE = (
    REPO_ROOT / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja"
    if REPO_ROOT is not None
    and (REPO_ROOT / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja").exists()
    else None
)

BAND_PATTERNS = {
    # Layers 18..33 (16 of 52 layers, 34.6%-63.5% depth) — centered on Glimmer Scope's L21-L27 peak
    "middle": (
        r".*language_model\.layers\.(1[89]|2\d|3[0-3])\."
        r"(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    ),
    # Full 52-layer baseline matching Halo's official muse-glimmer-30b-ultrachat-lora.yaml
    "full": (
        r".*language_model\.layers\.\d+\."
        r"(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    ),
}

BAND_LAYER_SETS = {
    "middle": set(range(18, 34)),
    "full": set(range(0, 52)),
}


def build_config(
    root: Path,
    template: Path,
    steps: int,
    band: str = "middle",
    lora_r: int = 32,
    learning_rate: float = 1e-4,
    seed: int = 42,
) -> dict:
    if band not in BAND_PATTERNS:
        raise ValueError(f"Unsupported band {band!r}; choose from {sorted(BAND_PATTERNS)}")
    return {
        "model_name_or_path": MODEL,
        "model_revision": REVISION,
        "use_liger_kernel": False,
        "dataset": [str(root / "train.jsonl")],
        "conversation_field": "messages",
        "reasoning_effort_field": "reasoning_effort",
        "test_size": 0.02,
        "use_peft": True,
        "lora_r": lora_r,
        "lora_alpha": lora_r * 2,
        "lora_dropout": 0.05,
        "lora_target_modules": BAND_PATTERNS[band],
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "max_steps": steps,
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_steps": min(12, max(2, steps // 10)),
        "max_length": 1024,
        "packing": False,
        "seed": seed,
        "output_dir": str(root / "checkpoints"),
        "eval_strategy": "no",
        "save_strategy": "steps",
        "save_steps": steps,
        "save_total_limit": 1,
        "save_only_model": True,
        "logging_steps": 1,
        "logging_first_step": True,
        "disable_tqdm": True,
        "report_to": "none",
        "push_to_hub": False,
        "chat_template": str(template),
        "force_chat_template": True,
        "assistant_message_template": "<|start|>assistant",
        "train_on_completions_only": True,
        "log_decoded_samples": False,
        "generate_eval_examples": False,
    }


def verify_checkpoint(checkpoint_dir: Path, band: str = "middle") -> dict:
    from safetensors import safe_open

    checkpoint_dir = Path(checkpoint_dir)
    expected_layers = BAND_LAYER_SETS[band]
    seen_layers = set()
    lora_keys = []
    with safe_open(checkpoint_dir / "adapter_model.safetensors", framework="pt", device="cpu") as bundle:
        for key in bundle.keys():
            if "vision_tower" in key or "projector" in key or "self_attn.gate_proj" in key:
                raise ValueError(f"Disallowed adapted module key found in checkpoint: {key}")
            if ".lora_" not in key:
                continue
            lora_keys.append(key)
            match = re.search(r"language_model\.layers\.(\d+)\.", key)
            if not match:
                raise ValueError(f"Unexpected LoRA key outside language_model.layers: {key}")
            layer_idx = int(match.group(1))
            if layer_idx not in expected_layers:
                raise ValueError(f"Layer {layer_idx} adapted outside {band} band ({min(expected_layers)}..{max(expected_layers)})")
            seen_layers.add(layer_idx)

    if seen_layers != expected_layers:
        raise ValueError(f"Expected adapted layers {sorted(expected_layers)}, found {sorted(seen_layers)}")

    trainer = json.loads((checkpoint_dir / "trainer_state.json").read_text(encoding="utf-8"))
    losses = [row["loss"] for row in trainer.get("log_history", []) if "loss" in row]
    if not losses or not all(math.isfinite(loss) for loss in losses):
        raise ValueError("Missing or non-finite training losses in trainer_state.json")

    report = {
        "band": band,
        "adapted_layers": len(seen_layers),
        "lora_tensors": len(lora_keys),
        "logged_steps": len(losses),
        "first_loss": round(losses[0], 5),
        "last_loss": round(losses[-1], 5),
    }
    print("GLIMMER_ARCHETYPES_EXPORT_OK", json.dumps(report), flush=True)
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Output directory (outside repo, e.g. /tmp/glimmer-archetypes)")
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--band", choices=sorted(BAND_PATTERNS), default="middle")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeat-archetypes", type=int, default=2)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--verify", action="store_true")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.verify:
        verify_checkpoint(args.root, band=args.band)
        return
    if not args.template or not args.template.exists():
        parser.error("Missing Muse Glimmer chat template (--template)")
    if args.steps < 3:
        parser.error("--steps must be at least 3")

    root = args.root.resolve()
    data_summary = prepare(root, seed=args.seed, repeat_archetypes=args.repeat_archetypes)
    recipe = root / "archetypes-sft.yaml"
    config = build_config(
        root=root,
        template=args.template.resolve(),
        steps=args.steps,
        band=args.band,
        lora_r=args.lora_r,
        learning_rate=args.lr,
        seed=args.seed,
    )
    recipe.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("GLIMMER_ARCHETYPES_PREPARED", json.dumps({**data_summary, "band": args.band, "recipe": str(recipe)}), flush=True)
    if not args.prepare_only:
        import os

        env = os.environ.copy()
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        if REPO_ROOT is not None:
            env["PYTHONPATH"] = f"{REPO_ROOT}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(REPO_ROOT)
            sft_entry = str(REPO_ROOT / "scripts" / "training" / "sft.py")
            cmd = (
                [sys.executable, sft_entry, str(recipe)]
                if args.gpus == 1
                else ["torchrun", f"--nproc_per_node={args.gpus}", sft_entry, str(recipe)]
            )
        else:
            cmd = ["halo", "launch", "sft", str(recipe), "-n", str(args.gpus)]
        subprocess.run(cmd, env=env, check=True)
        verify_checkpoint(root / "checkpoints" / f"checkpoint-{args.steps}", band=args.band)


if __name__ == "__main__":
    main()
