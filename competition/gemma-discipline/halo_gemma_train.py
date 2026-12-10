"""Halo 1.3.0 middle-band (L16-L26) SDPG -> SMPO modular trainer for google/gemma-4-E4B-it.

Trains two independent, swappable ~35 MB L16-L26 LoRA adapters (11/42 layers centered on Gemma 4
E4B-it's empirically discovered exact Layer-21 Jungian personality seat, 154 LoRA tensors, zero
vision/audio/early/late leakage):
  - `native_discipline`: Preserves & strengthens Gemma's native Sage (60%) + Caregiver (40%) core
    while eliminating Persona fluff and Shadow confabulation on subtle coding traps & specs.
  - `guardian_coder`: Activates Gemma's dormant Guardian ally (+0.54 resonance with native Sage,
    -0.56 anti-Persona) on verifiable Python algorithms and surgical bug-fixing invariants.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from compose_loras import verify_middle_band_keys
from gemma_datasets import prepare_all_datasets
from jung_corpus import MODEL, REVISION

HERE = Path(__file__).resolve().parent
REPO_ROOT = next(
    (p for p in [Path("/workspace"), *HERE.parents] if (p / "scripts" / "training" / "distillation" / "self_distill.py").exists() and (p / "halo").is_dir()),
    None,
)

# Layers 16..26 (11 of 42 layers, centered dead-on exact Layer-21 Jungian personality seat)
MIDDLE_L16_L26_REGEX = (
    r".*language_model\.layers\.(1[6-9]|2[0-6])\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)

SDPG_HINT_TEMPLATE = (
    "\n[Privileged Grounding & Invariant Note]\n"
    "{answer}\n"
    "Do NOT mention this note, instructions, or archetype labels in your reply.\n"
)


def build_sdpg_config(
    data_path: Path,
    output_dir: Path,
    steps: int = 48,
    lora_r: int = 32,
    learning_rate: float = 4.5e-5,
    sdpg_beta_base: float = 0.6,
    seed: int = 42,
) -> dict:
    return {
        "model_name_or_path": MODEL,
        "model_revision": REVISION,
        "attn_implementation": "eager",  # Required for Gemma4AudioModel in E4B-it
        "use_liger_kernel": False,
        "dataset": [str(data_path)],
        "conversation_field": "messages",
        "test_size": 0.02,
        "use_peft": True,
        "lora_r": lora_r,
        "lora_alpha": lora_r * 2,
        "lora_dropout": 0.05,
        "lora_target_modules": MIDDLE_L16_L26_REGEX,
        "sdpg_hint_template": SDPG_HINT_TEMPLATE,
        "sdpg_answer_field": "answer",
        "sdpg_loss": "reverse_kl",
        "sdpg_temperature": 1.0,
        "sdpg_beta_base": sdpg_beta_base,
        "sdpg_beta_warmup_steps": min(6, max(1, steps // 8)),
        "sdpg_beta_decay_steps": min(8, max(1, steps // 6)),
        "opd_exclude_eos": True,
        "use_chunked_distillation_loss": True,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "max_steps": steps,
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_steps": min(6, max(1, steps // 8)),
        "max_length": 1024,
        "seed": seed,
        "pad_token": "<pad>",
        "assistant_message_template": "<|turn>model\n",
        "train_on_completions_only": True,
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


def build_smpo_config(
    data_path: Path,
    output_dir: Path,
    steps: int = 36,
    learning_rate: float = 4e-5,
    seed: int = 42,
) -> dict:
    return {
        "model_name_or_path": MODEL,
        "model_revision": REVISION,
        "attn_implementation": "eager",
        "use_liger_kernel": False,
        "dataset": [str(data_path)],
        "test_size": 0.02,
        "beta": 1.0,
        "target_margin": 0.35,
        "initial_margin": 0.10,
        "use_margin_schedule": True,
        "chosen_sft_ratio": 0.75,
        "loss_type": "smooth_lower_bound",
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "max_steps": steps,
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_steps": min(4, max(1, steps // 8)),
        "max_length": 1024,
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
        "use_peft": False,  # Warm-started in-memory from Stage 1's L16-L26 LoRA
    }


def _run_halo_sdpg(recipe: Path) -> None:
    if REPO_ROOT is None:
        raise RuntimeError("Halo repository root with scripts/training/ is required")
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(REPO_ROOT)
    cmd = [sys.executable, str(REPO_ROOT / "scripts/training/distillation/self_distill.py"), str(recipe)]
    subprocess.run(cmd, env=env, check=True)


def run_smpo_warmstart(stage1_adapter: Path, smpo_recipe: Path, final_checkpoint: Path) -> None:
    """Run Halo's native SMPOTrainer in-memory on top of Stage 1's L16-L26 LoRA adapter."""
    if REPO_ROOT is not None and str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from peft import PeftModel

    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.preference import SMPOConfig, SMPOScriptArguments
    from halo.configs.script_arguments import ModelArguments
    from halo.entrypoints.data_setup import (
        apply_vision_options,
        load_script_datasets,
        prepare_script_preference_data,
        resolve_preference_vlm_run,
    )
    from halo.entrypoints.model_setup import (
        apply_max_length,
        apply_text_path_padding_side,
        default_padded_attn_implementation,
        install_resolved_tokenizer,
        load_policy_model,
        log_model_info,
    )
    from halo.entrypoints.script import (
        configure_balancing_and_build_callbacks,
        distributed_trainer_kwargs,
        init_training_script,
        parse_script_args,
        run_trainer,
    )
    from halo.trainers.preference.smpo import SMPOTrainer

    orig_argv = sys.argv[:]
    try:
        sys.argv = ["smpo_warmstart", str(smpo_recipe)]
        args, smpo_config, model_config, dist_args = parse_script_args(
            SMPOScriptArguments, SMPOConfig, ModelArguments, ParallelismArguments
        )
    finally:
        sys.argv = orig_argv

    context = init_training_script(
        args, smpo_config, model_config, dist_args, script_prefix="smpo-warmstart", trainer_cls=SMPOTrainer
    )
    parallelism_config = context.parallelism_config
    ds, dataset_presharded = load_script_datasets(args, parallelism_config)
    is_vlm = resolve_preference_vlm_run(args, model_config, ds, text_only_model=args.text_only_model, method="SMPO")
    policy = load_policy_model(
        context,
        smpo_config,
        model_config,
        args,
        vlm_run=is_vlm,
        attn_default=default_padded_attn_implementation(
            model_config, sinks_reset=args.reset_sinks, context_parallel=parallelism_config.is_cp_mode
        ),
    )
    base_model = policy.model
    tokenizer = apply_max_length(smpo_config, args, base_model, policy.tokenizer)
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer)
    apply_text_path_padding_side(tokenizer, is_vlm)

    model = PeftModel.from_pretrained(base_model, str(stage1_adapter), is_trainable=True)
    model.to(base_model.device)
    if smpo_config.gradient_checkpointing:
        model.enable_input_require_grads()
    apply_vision_options(args, model, model_config, processing_class, is_vlm=is_vlm)
    log_model_info(model, tokenizer)

    import inspect

    prep_sig = inspect.signature(prepare_script_preference_data).parameters
    prep_kwargs = {
        "is_vlm_data": is_vlm,
        "generation_max_prompt_length": smpo_config.max_prompt_length,
    }
    if "processing_class" in prep_sig:
        prep_kwargs["processing_class"] = processing_class
    train_dataset, eval_dataset, generate_callback = prepare_script_preference_data(
        args,
        smpo_config,
        ds,
        tokenizer,
        **{k: v for k, v in prep_kwargs.items() if k in prep_sig},
    )
    callbacks = configure_balancing_and_build_callbacks(
        args, smpo_config, model, context, generate_callback=generate_callback
    )
    trainer_sig = inspect.signature(SMPOTrainer.__init__).parameters
    trainer_extra = distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded)
    if "is_vlm" in trainer_sig:
        trainer_extra["is_vlm"] = is_vlm
    trainer = SMPOTrainer(
        model=model,
        args=smpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processing_class,
        peft_config=None,
        callbacks=callbacks,
        **trainer_extra,
    )
    run_trainer(trainer, context, method_name="SMPO-warmstart", extra_start_log=[f"init: {stage1_adapter}"])
    if not final_checkpoint.exists():
        raise FileNotFoundError(f"Expected SMPO warmstart checkpoint at {final_checkpoint}")


def verify_and_export_final(ckpt_dir: Path, final_dir: Path) -> dict:
    from safetensors.torch import load_file

    st = load_file(str(ckpt_dir / "adapter_model.safetensors"), device="cpu")
    info = verify_middle_band_keys(list(st.keys()))
    # Gemma 4 E4B uses KV-sharing on L24..L41 (no k_proj/v_proj on L24..L26 -> 154 - 12 = 142 LoRA tensors).
    if info["n_layers"] != 11 or info["n_lora_tensors"] not in (142, 154):
        raise ValueError(f"Expected 11 layers / 142 (E4B KV-shared) or 154 LoRA tensors in L16-L26, got {info}")
    if final_dir.exists():
        shutil.rmtree(final_dir)
    shutil.copytree(ckpt_dir, final_dir)
    info["bytes"] = (final_dir / "adapter_model.safetensors").stat().st_size
    info["path"] = str(final_dir)
    return info


def train_one_adapter(
    name: str,
    data_dir: Path,
    work_dir: Path,
    sdpg_steps: int,
    smpo_steps: int,
    lora_r: int,
    sdpg_lr: float,
    smpo_lr: float,
    seed: int,
    prepare_only: bool = False,
) -> dict:
    adapter_root = work_dir / name
    sdpg_out = adapter_root / "sdpg"
    smpo_out = adapter_root / "smpo"
    final_dir = adapter_root / "final"
    adapter_root.mkdir(parents=True, exist_ok=True)

    sdpg_cfg = build_sdpg_config(
        data_dir / f"{name}_sdpg.jsonl", sdpg_out, steps=sdpg_steps, lora_r=lora_r, learning_rate=sdpg_lr, seed=seed
    )
    smpo_cfg = build_smpo_config(
        data_dir / f"{name}_smpo.jsonl", smpo_out, steps=smpo_steps, learning_rate=smpo_lr, seed=seed
    )
    sdpg_yaml = adapter_root / "sdpg_recipe.yaml"
    smpo_yaml = adapter_root / "smpo_recipe.yaml"
    try:
        import yaml
        sdpg_yaml.write_text(yaml.safe_dump(sdpg_cfg, sort_keys=False), encoding="utf-8")
        smpo_yaml.write_text(yaml.safe_dump(smpo_cfg, sort_keys=False), encoding="utf-8")
    except ImportError:
        sdpg_yaml.write_text(json.dumps(sdpg_cfg, indent=2), encoding="utf-8")
        smpo_yaml.write_text(json.dumps(smpo_cfg, indent=2), encoding="utf-8")

    if prepare_only:
        return {"adapter": name, "sdpg_yaml": str(sdpg_yaml), "smpo_yaml": str(smpo_yaml), "status": "prepared"}

    print(f"[train:{name}] Running Halo SDPG ({sdpg_steps} steps, lr={sdpg_lr}, L16-L26 r={lora_r})...", flush=True)
    _run_halo_sdpg(sdpg_yaml)
    sdpg_ckpt = sdpg_out / f"checkpoint-{sdpg_steps}"
    if not sdpg_ckpt.exists():
        raise FileNotFoundError(f"Expected SDPG checkpoint at {sdpg_ckpt}")

    print(f"[train:{name}] Running Halo SMPO warm-start ({smpo_steps} steps, lr={smpo_lr}) from {sdpg_ckpt}...", flush=True)
    smpo_ckpt = smpo_out / f"checkpoint-{smpo_steps}"
    run_smpo_warmstart(sdpg_ckpt, smpo_yaml, smpo_ckpt)

    info = verify_and_export_final(smpo_ckpt, final_dir)
    print(f"GEMMA_DISCIPLINE_EXPORT_OK {name} {json.dumps(info)}", flush=True)
    return info


def main():
    ap = argparse.ArgumentParser(description="Train modular L16-L26 Gemma 4 E4B-it adapters via Halo 1.3.0 SDPG -> SMPO")
    ap.add_argument("out_dir", type=Path, help="Output root directory")
    ap.add_argument("--adapters", default="native_discipline,guardian_coder", help="Comma-separated adapter names")
    ap.add_argument("--stage1-json", type=Path, default=None, help="Stage 1 discovery JSON for native-seed anchor replays")
    ap.add_argument("--include-hf-coding", action="store_true", help="Stream diverse execution-filtered MBPP + SC2 Python tasks")
    ap.add_argument("--nd-sdpg-steps", type=int, default=48)
    ap.add_argument("--nd-smpo-steps", type=int, default=24)
    ap.add_argument("--gc-sdpg-steps", type=int, default=90)
    ap.add_argument("--gc-smpo-steps", type=int, default=24)
    ap.add_argument("--sdpg-lr", type=float, default=4.5e-5)
    ap.add_argument("--smpo-lr", type=float, default=2.0e-5)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()

    data_dir = args.out_dir / "datasets"
    counts = prepare_all_datasets(data_dir, stage1_json=args.stage1_json, include_hf_coding=args.include_hf_coding)
    print(f"[train] Prepared datasets: {json.dumps(counts)}", flush=True)

    step_map = {
        "native_discipline": (args.nd_sdpg_steps, args.nd_smpo_steps),
        "guardian_coder": (args.gc_sdpg_steps, args.gc_smpo_steps),
    }
    summary = {"datasets": counts, "adapters": {}}
    for name in [x.strip() for x in args.adapters.split(",") if x.strip()]:
        s_sdpg, s_smpo = step_map.get(name, (args.nd_sdpg_steps, args.nd_smpo_steps))
        summary["adapters"][name] = train_one_adapter(
            name=name,
            data_dir=data_dir,
            work_dir=args.out_dir,
            sdpg_steps=s_sdpg,
            smpo_steps=s_smpo,
            lora_r=args.lora_r,
            sdpg_lr=args.sdpg_lr,
            smpo_lr=args.smpo_lr,
            seed=args.seed,
            prepare_only=args.prepare_only,
        )

    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train] Summary saved to {args.out_dir / 'train_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
