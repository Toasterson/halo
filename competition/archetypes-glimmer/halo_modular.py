"""Halo 1.3.0 modular L18-L33 archetype trainer: SDPG privileged self-distillation + SMPO contrastive polishing.

Trains one independent, swappable L18-L33 middle-band LoRA adapter (`113 MB`, 16/52 layers) per archetype
(`sage`, `guardian`, `healer`, `explorer`, `heyoka`) that can be hot-swapped or composed at arbitrary
percentages via `compose_voices.py`.

Modes:
  - `sdpg`      : Halo `scripts/training/distillation/self_distill.py` (SDPG, arXiv:2606.04036) with
                  privileged Akh-Medu voice directions and optional Layer-24 SAE persona-vector confidence
                  weighting (Chen et al., 2025).
  - `smpo`      : Halo `scripts/training/preference/smpo.py` (reference-free length-normalized margin
                  preference optimization with `chosen_sft_ratio=0.75`).
  - `sdpg+smpo` : Full two-stage paper-backed pipeline: Stage 1 Halo SDPG privileged self-distillation ->
                  Stage 2 Halo SMPO contrastive polishing warm-started in-memory from Stage 1's L18-L33 LoRA.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from halo_archetypes import BAND_PATTERNS, DEFAULT_TEMPLATE, REPO_ROOT, verify_checkpoint
from modular_voices import MODEL, MODULAR_ARCHETYPES, REVISION, prepare_modular_voice

SDPG_HINT_TEMPLATE = (
    "\n[Privileged Voice & Grounding Direction]\n"
    "{answer}\n"
    "Do NOT mention this direction, role-play, or archetype names.\n"
)


def build_sdpg_config(
    data_path: Path,
    output_dir: Path,
    template: Path,
    steps: int = 44,
    lora_r: int = 32,
    learning_rate: float = 1e-4,
    sdpg_beta_base: float = 0.5,
    use_confidence: bool = True,
    seed: int = 42,
) -> dict:
    cfg = {
        "model_name_or_path": MODEL,
        "model_revision": REVISION,
        "use_liger_kernel": False,
        "dataset": [str(data_path)],
        "conversation_field": "messages",
        "reasoning_effort_field": "reasoning_effort",
        "test_size": 0.02,
        "use_peft": True,
        "lora_r": lora_r,
        "lora_alpha": lora_r * 2,
        "lora_dropout": 0.05,
        "lora_target_modules": BAND_PATTERNS["middle"],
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
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "max_steps": steps,
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_steps": min(6, max(1, steps // 8)),
        "max_length": 1024,
        "seed": seed,
        "output_dir": str(output_dir),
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
    }
    if use_confidence:
        cfg["confidence_field"] = "confidence"
        cfg["confidence_power"] = 2.0
        cfg["confidence_weight_opd"] = True
    return cfg


def build_smpo_config(
    data_path: Path,
    output_dir: Path,
    template: Path,
    steps: int = 36,
    lora_r: int = 32,
    learning_rate: float = 4e-5,
    seed: int = 42,
    use_peft: bool = True,
) -> dict:
    cfg = {
        "model_name_or_path": MODEL,
        "model_revision": REVISION,
        "use_liger_kernel": False,
        "dataset": [str(data_path)],
        "reasoning_effort_field": "reasoning_effort",
        "test_size": 0.02,
        "beta": 1.0,
        "target_margin": 0.35,
        "initial_margin": 0.1,
        "use_margin_schedule": True,
        "chosen_sft_ratio": 0.75,
        "loss_type": "smooth_lower_bound",
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "max_steps": steps,
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_steps": min(4, max(1, steps // 8)),
        "max_length": 1024,
        "max_prompt_length": 512,
        "seed": seed,
        "output_dir": str(output_dir),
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
        "use_peft": use_peft,
    }
    if use_peft:
        cfg["lora_r"] = lora_r
        cfg["lora_alpha"] = lora_r * 2
        cfg["lora_dropout"] = 0.05
        cfg["lora_target_modules"] = BAND_PATTERNS["middle"]
    return cfg


def _run_halo_script(script_rel: str, recipe: Path) -> None:
    if REPO_ROOT is None:
        raise RuntimeError("Halo repository root with scripts/training/ is required")
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(REPO_ROOT)
    cmd = [sys.executable, str(REPO_ROOT / script_rel), str(recipe)]
    subprocess.run(cmd, env=env, check=True)


def run_smpo_warmstart(
    stage1_adapter: Path,
    smpo_recipe: Path,
    final_checkpoint: Path,
) -> None:
    """Run Halo's native SMPOTrainer in-memory on top of Stage 1's L18-L33 LoRA adapter."""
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

    train_dataset, eval_dataset, generate_callback = prepare_script_preference_data(
        args,
        smpo_config,
        ds,
        tokenizer,
        processing_class=processing_class,
        is_vlm_data=is_vlm,
        generation_max_prompt_length=smpo_config.max_prompt_length,
    )
    callbacks = configure_balancing_and_build_callbacks(
        args, smpo_config, model, context, generate_callback=generate_callback
    )
    trainer = SMPOTrainer(
        model=model,
        args=smpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processing_class,
        peft_config=None,
        callbacks=callbacks,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
        is_vlm=is_vlm,
    )
    run_trainer(trainer, context, method_name="SMPO-warmstart", extra_start_log=[f"init: {stage1_adapter}"])
    if not final_checkpoint.exists():
        raise FileNotFoundError(f"Expected SMPO warmstart checkpoint at {final_checkpoint}")


def _link_or_copy_final(src_ckpt: Path, final_dir: Path) -> None:
    if final_dir.exists():
        shutil.rmtree(final_dir)
    shutil.copytree(src_ckpt, final_dir)


def train_one_voice(
    root: Path,
    voice: str,
    template: Path,
    mode: str,
    sdpg_steps: int,
    smpo_steps: int,
    lora_r: int,
    sdpg_lr: float,
    smpo_lr: float,
    sdpg_beta: float,
    sae_confidence: dict[str, float] | None,
    seed: int,
    prepare_only: bool,
) -> dict:
    summary = prepare_modular_voice(
        root=root,
        voice=voice,
        seed=seed,
        sae_confidence=sae_confidence,
        include_expanded=True,
        include_general_inoculation=True,
    )
    voice_dir = root / voice
    sdpg_recipe = voice_dir / "sdpg-config.yaml"
    smpo_recipe = voice_dir / "smpo-config.yaml"

    sdpg_cfg = build_sdpg_config(
        data_path=Path(summary["sdpg_path"]),
        output_dir=voice_dir / "sdpg" / "checkpoints",
        template=template,
        steps=sdpg_steps,
        lora_r=lora_r,
        learning_rate=sdpg_lr,
        sdpg_beta_base=sdpg_beta,
        use_confidence=True,
        seed=seed,
    )
    smpo_cfg = build_smpo_config(
        data_path=Path(summary["smpo_path"]),
        output_dir=voice_dir / "smpo" / "checkpoints",
        template=template,
        steps=smpo_steps,
        lora_r=lora_r,
        learning_rate=smpo_lr,
        seed=seed,
        use_peft=(mode == "smpo"),
    )
    sdpg_recipe.write_text(json.dumps(sdpg_cfg, indent=2) + "\n", encoding="utf-8")
    smpo_recipe.write_text(json.dumps(smpo_cfg, indent=2) + "\n", encoding="utf-8")
    print(
        "GLIMMER_MODULAR_PREPARED",
        json.dumps({**summary, "mode": mode, "sdpg_recipe": str(sdpg_recipe), "smpo_recipe": str(smpo_recipe)}),
        flush=True,
    )
    if prepare_only:
        return summary

    final_dir = voice_dir / "final"
    if mode == "sdpg":
        _run_halo_script("scripts/training/distillation/self_distill.py", sdpg_recipe)
        ckpt = voice_dir / "sdpg" / "checkpoints" / f"checkpoint-{sdpg_steps}"
        verify_checkpoint(ckpt, band="middle")
        _link_or_copy_final(ckpt, final_dir)
    elif mode == "smpo":
        _run_halo_script("scripts/training/preference/smpo.py", smpo_recipe)
        ckpt = voice_dir / "smpo" / "checkpoints" / f"checkpoint-{smpo_steps}"
        verify_checkpoint(ckpt, band="middle")
        _link_or_copy_final(ckpt, final_dir)
    elif mode == "sdpg+smpo":
        _run_halo_script("scripts/training/distillation/self_distill.py", sdpg_recipe)
        stage1_ckpt = voice_dir / "sdpg" / "checkpoints" / f"checkpoint-{sdpg_steps}"
        verify_checkpoint(stage1_ckpt, band="middle")
        stage2_ckpt = voice_dir / "smpo" / "checkpoints" / f"checkpoint-{smpo_steps}"
        run_smpo_warmstart(stage1_ckpt, smpo_recipe, stage2_ckpt)
        verify_checkpoint(stage2_ckpt, band="middle")
        _link_or_copy_final(stage2_ckpt, final_dir)
    else:
        raise ValueError(f"Unsupported mode {mode!r}")

    print("GLIMMER_MODULAR_VOICE_DONE", json.dumps({"voice": voice, "mode": mode, "final": str(final_dir)}), flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Output directory for modular voices")
    p.add_argument(
        "--voices",
        nargs="+",
        choices=MODULAR_ARCHETYPES,
        default=list(MODULAR_ARCHETYPES),
        help="Subset of modular archetypes to prepare/train",
    )
    p.add_argument("--mode", choices=("sdpg", "smpo", "sdpg+smpo"), default="sdpg+smpo")
    p.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    p.add_argument("--sdpg-steps", type=int, default=44)
    p.add_argument("--smpo-steps", type=int, default=36)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--sdpg-lr", type=float, default=1e-4)
    p.add_argument("--smpo-lr", type=float, default=4e-5)
    p.add_argument("--sdpg-beta", type=float, default=0.5)
    p.add_argument("--sae-confidence", type=Path, default=None, help="Optional JSON mapping fam:state:voice -> conf")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prepare-only", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if not args.template or not args.template.exists():
        raise SystemExit("Missing Muse Glimmer chat template (--template)")
    sae_conf = json.loads(args.sae_confidence.read_text(encoding="utf-8")) if args.sae_confidence else None
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for voice in args.voices:
        train_one_voice(
            root=root,
            voice=voice,
            template=args.template.resolve(),
            mode=args.mode,
            sdpg_steps=args.sdpg_steps,
            smpo_steps=args.smpo_steps,
            lora_r=args.lora_r,
            sdpg_lr=args.sdpg_lr,
            smpo_lr=args.smpo_lr,
            sdpg_beta=args.sdpg_beta,
            sae_confidence=sae_conf,
            seed=args.seed,
            prepare_only=args.prepare_only,
        )


if __name__ == "__main__":
    main()
