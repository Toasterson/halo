"""Launch Halo SFT with Asymmetric Semantic Gloss Initialization (FVT + Input-Output Asymmetry).

Hooks halo.entrypoints.model_setup.configure_run_tokenizer right after Halo grows the vocabulary
and before PEFT copies embed_tokens and lm_head into trainable modules_to_save wrappers:
  - embed_tokens (E_in): uniform mean of stock gloss subword embeddings, calibrated to stock mean L2 norm.
  - lm_head (E_out): head-weighted average [k, k-1, ..., 1] of stock gloss subword rows, calibrated to stock lm_head norm.
"""

import os
import runpy
import sys
from pathlib import Path

import halo
import halo.entrypoints.model_setup as model_setup
import halo.model_loading.tokenizer_setup as tokenizer_setup
import torch

from prototype_v4 import GLOSS_MAP

BASE_VOCAB = 200019


def _apply_asymmetric_semantic_init(model, tokenizer):
    if model is None:
        return
    in_weight = model.get_input_embeddings().weight
    out_weight = model.get_output_embeddings().weight
    if in_weight.shape[0] <= BASE_VOCAB or out_weight.shape[0] <= BASE_VOCAB:
        return

    with torch.no_grad():
        stock_in = in_weight[:BASE_VOCAB].float()
        stock_out = out_weight[:BASE_VOCAB].float()
        target_in_norm = stock_in.norm(dim=-1).mean().clamp_min(1e-6)
        target_out_norm = stock_out.norm(dim=-1).mean().clamp_min(1e-6)

        initialized = 0
        for glyph, gloss in GLOSS_MAP.items():
            g_ids = tokenizer.encode(glyph, add_special_tokens=False)
            if len(g_ids) != 1 or g_ids[0] < BASE_VOCAB:
                continue
            tid = g_ids[0]
            src_ids = [t for t in tokenizer.encode(gloss, add_special_tokens=False) if 0 <= t < BASE_VOCAB]
            if not src_ids:
                continue

            # E_in: uniform FVT subword mean + stock L2 norm calibration
            vec_in = stock_in[src_ids].mean(dim=0)
            vec_in = vec_in * (target_in_norm / vec_in.norm().clamp_min(1e-6))
            in_weight[tid].copy_(vec_in.to(dtype=in_weight.dtype, device=in_weight.device))

            # E_out (lm_head): asymmetric head-weighted average [k, k-1, ..., 1] + stock lm_head L2 norm calibration
            k = len(src_ids)
            weights = torch.arange(k, 0, -1, dtype=torch.float32, device=stock_out.device)
            weights = (weights / weights.sum()).unsqueeze(-1)
            vec_out = (stock_out[src_ids] * weights).sum(dim=0)
            vec_out = vec_out * (target_out_norm / vec_out.norm().clamp_min(1e-6))
            out_weight[tid].copy_(vec_out.to(dtype=out_weight.dtype, device=out_weight.device))
            initialized += 1

    if int(os.environ.get("RANK", "0")) == 0:
        print(
            f"HIGH_GRUG_V4_SEMANTIC_INIT_OK initialized={initialized} "
            f"target_in_norm={target_in_norm.item():.4f} target_out_norm={target_out_norm.item():.4f}",
            flush=True,
        )


def _install_hook():
    orig_configure = tokenizer_setup.configure_run_tokenizer

    def wrapped_configure(args, model, tokenizer, *pargs, **kwargs):
        resolved = orig_configure(args, model, tokenizer, *pargs, **kwargs)
        _apply_asymmetric_semantic_init(model, resolved)
        return resolved

    tokenizer_setup.configure_run_tokenizer = wrapped_configure
    model_setup.configure_run_tokenizer = wrapped_configure


def _find_sft_script() -> Path:
    candidates = [
        Path(halo.__file__).resolve().parent.parent / "scripts" / "training" / "sft.py",
        Path("/app/scripts/training/sft.py"),
        Path("/workspace/scripts/training/sft.py"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not locate Halo scripts/training/sft.py in {candidates}")


def main():
    _install_hook()
    sft_script = _find_sft_script()
    sys.argv = [str(sft_script), *sys.argv[1:]]
    runpy.run_path(str(sft_script), run_name="__main__")


if __name__ == "__main__":
    main()
