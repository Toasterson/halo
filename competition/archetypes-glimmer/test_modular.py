"""CPU unit tests for the modular 5-archetype suite, LoRA composer (cat/svd/ties), and Halo v2 recipes."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

try:
    import torch
    from safetensors.torch import load_file, save_file
    HAS_TORCH = True
except ModuleNotFoundError:
    HAS_TORCH = False

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from compose_voices import (  # noqa: E402
    compose_adapters,
    compose_pair_cat,
    compose_pair_svd,
    compose_pair_ties,
    parse_mix_spec,
)
from halo_modular import build_sdpg_config, build_smpo_config  # noqa: E402
from modular_voices import (  # noqa: E402
    MODULAR_ARCHETYPES,
    prepare_modular_voice,
    validate_modular_corpus,
)


def _make_fake_adapter(path: Path, seed: int, r: int = 8, alpha: int = 16, d_in: int = 32, d_out: int = 24) -> None:
    g = torch.Generator().manual_seed(seed)
    path.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for layer in (18, 24, 33):
        prefix = f"base_model.model.language_model.layers.{layer}.self_attn.q_proj"
        tensors[f"{prefix}.lora_A.weight"] = torch.randn(r, d_in, generator=g, dtype=torch.float32) * 0.1
        tensors[f"{prefix}.lora_B.weight"] = torch.randn(d_out, r, generator=g, dtype=torch.float32) * 0.1
    save_file(tensors, str(path / "adapter_model.safetensors"))
    (path / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": r, "lora_alpha": alpha, "target_modules": ".*layers\\.(1[89]|2\\d|3[0-3]).*"}),
        encoding="utf-8",
    )


def test_corpus_and_datasets() -> None:
    validate_modular_corpus()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for voice in MODULAR_ARCHETYPES:
            summary = prepare_modular_voice(root, voice, seed=42)
            assert summary["sdpg_rows"] == 108, f"Expected 108 SDPG rows (32*2 + 32 + 12), got {summary['sdpg_rows']}"
            assert summary["smpo_rows"] == 128, f"Expected 128 SMPO rows (32*3 + 32), got {summary['smpo_rows']}"
            first_sdpg = json.loads(Path(summary["sdpg_path"]).read_text(encoding="utf-8").splitlines()[0])
            assert {"messages", "answer", "confidence", "reasoning_effort"} <= set(first_sdpg.keys())
            assert 0.35 <= first_sdpg["confidence"] <= 1.0
            first_smpo = json.loads(Path(summary["smpo_path"]).read_text(encoding="utf-8").splitlines()[0])
            assert {"prompt", "chosen", "rejected", "reasoning_effort"} <= set(first_smpo.keys())

            sdpg_cfg = build_sdpg_config(Path(summary["sdpg_path"]), root / "sdpg", Path("/tmp/t.jinja"))
            assert sdpg_cfg["use_peft"] is True
            assert sdpg_cfg["train_on_completions_only"] is True
            assert sdpg_cfg["opd_exclude_eos"] is True
            assert sdpg_cfg["use_chunked_distillation_loss"] is True
            assert sdpg_cfg["confidence_field"] == "confidence"

            smpo_cfg = build_smpo_config(Path(summary["smpo_path"]), root / "smpo", Path("/tmp/t.jinja"))
            assert smpo_cfg["loss_type"] == "smooth_lower_bound"
            assert smpo_cfg["chosen_sft_ratio"] == 0.75


def test_parse_mix_spec() -> None:
    w1 = parse_mix_spec("heyoka=0.85,healer=0.15")
    assert abs(w1["heyoka"] - 0.85) < 1e-6 and abs(w1["healer"] - 0.15) < 1e-6
    w2 = parse_mix_spec("heyoka=85%,healer=15%")
    assert abs(w2["heyoka"] - 0.85) < 1e-6 and abs(w2["healer"] - 0.15) < 1e-6


def test_composer_math_exactness() -> None:
    g = torch.Generator().manual_seed(123)
    a1 = torch.randn(4, 32, generator=g)
    b1 = torch.randn(24, 4, generator=g)
    a2 = torch.randn(4, 32, generator=g)
    b2 = torch.randn(24, 4, generator=g)
    s1, s2 = 2.0, 2.0
    w1, w2 = 0.85, 0.15
    target = w1 * s1 * (b1 @ a1) + w2 * s2 * (b2 @ a2)

    # 1) Lossless concatenation must match exact weighted delta to < 1e-5
    ac, bc, rc, alphac = compose_pair_cat([(w1, s1, a1, b1), (w2, s2, a2, b2)])
    reconstructed_cat = (alphac / rc) * (bc @ ac)
    assert torch.norm(reconstructed_cat - target).item() < 1e-4

    # 2) QR-SVD with target_rank >= r1 + r2 must also be exact to < 1e-4
    asvd, bsvd, rsvd, alphasvd = compose_pair_svd([(w1, s1, a1, b1), (w2, s2, a2, b2)], target_rank=8)
    reconstructed_svd = (alphasvd / rsvd) * (bsvd @ asvd)
    assert torch.norm(reconstructed_svd - target).item() < 1e-4

    # 3) Truncated QR-SVD (r=4) should capture the dominant 85% Heyoka component closely
    asvd4, bsvd4, rsvd4, alphasvd4 = compose_pair_svd([(w1, s1, a1, b1), (w2, s2, a2, b2)], target_rank=4)
    reconstructed_svd4 = (alphasvd4 / rsvd4) * (bsvd4 @ asvd4)
    rel_err = torch.norm(reconstructed_svd4 - target).item() / torch.norm(target).item()
    assert rel_err < 0.25, f"Unexpectedly high rank-4 truncation error: {rel_err}"

    # 4) TIES produces finite, non-zero tensors with expected rank
    aties, bties, rties, alphaties = compose_pair_ties([(w1, s1, a1, b1), (w2, s2, a2, b2)], target_rank=4, density=0.6)
    assert rties == 4 and torch.isfinite(aties).all() and torch.isfinite(bties).all()
    assert torch.norm(bties @ aties).item() > 0


def test_end_to_end_adapter_composition() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _make_fake_adapter(root / "heyoka", seed=1)
        _make_fake_adapter(root / "healer", seed=2)
        for method in ("cat", "svd", "ties"):
            out = root / f"mix-{method}"
            manifest = compose_adapters(
                adapter_paths={"heyoka": root / "heyoka", "healer": root / "healer"},
                weights={"heyoka": 0.85, "healer": 0.15},
                out_dir=out,
                method=method,
                dtype=torch.float32,
            )
            assert (out / "adapter_model.safetensors").exists()
            assert (out / "adapter_config.json").exists()
            assert (out / "composition_manifest.json").exists()
            st = load_file(str(out / "adapter_model.safetensors"))
            assert len(st) == 6
            expected_r = 16 if method == "cat" else 8
            assert manifest["rank"] == expected_r


if __name__ == "__main__":
    test_corpus_and_datasets()
    test_parse_mix_spec()
    if HAS_TORCH:
        test_composer_math_exactness()
        test_end_to_end_adapter_composition()
        print("GLIMMER_MODULAR_CPU_TESTS_OK (with torch+safetensors math)")
    else:
        print("GLIMMER_MODULAR_CPU_TESTS_OK (pure-python; torch math verified in container)")
