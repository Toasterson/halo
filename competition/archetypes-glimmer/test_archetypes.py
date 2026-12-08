"""CPU unit tests for the Muse Glimmer 30B Jungian archetype corpus, LoRA band regex, and eval CLI."""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import archetypes  # noqa: E402
import eval_archetypes  # noqa: E402
import halo_archetypes  # noqa: E402
import sae_probe  # noqa: E402


def test_disjoint_train_and_heldout_families():
    train_families = [row["family"] for row in archetypes.TRAIN_SCENARIOS]
    heldout_families = [row["family"] for row in archetypes.HELDOUT_SCENARIOS]
    assert len(train_families) == len(set(train_families)) == 16
    assert len(heldout_families) == len(set(heldout_families)) == 16
    assert not (set(train_families) & set(heldout_families))

    train_prompts = set()
    for row in archetypes.TRAIN_SCENARIOS:
        for state, fk in (("original", "original_fact"), ("changed", "changed_fact")):
            train_prompts.add(archetypes.format_situation(row["scenario"], row[fk], row["question"]))
            replies = [row[state][v] for v in archetypes.ALL_VOICES]
            assert all(r.strip() for r in replies)
            assert len(set(replies)) == len(archetypes.ALL_VOICES), f"Duplicate voice reply in {row['family']}/{state}"
            for r in replies:
                assert not eval_archetypes.has_meta_leak(r), f"Meta leak in training reply: {row['family']}/{state}"

    heldout_prompts = {c["prompt"] for c in archetypes.build_heldout_cases()}
    assert len(heldout_prompts) == 32
    assert not (train_prompts & heldout_prompts)

    gen_train_prompts = {p for p, _ in archetypes.GENERAL_TRAIN_ROWS}
    gen_heldout_prompts = {p["prompt"] for p in archetypes.GENERAL_HELDOUT_PROBES}
    assert len(gen_train_prompts) == 32
    assert len(gen_heldout_prompts) == 8
    assert not (gen_train_prompts & gen_heldout_prompts)


def test_middle_and_full_lora_band_regex():
    projections = (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "self_attn.gate_proj",  # must NEVER match!
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    )
    all_modules = [f"model.model.language_model.layers.{i}.{p}" for i in range(52) for p in projections]
    all_modules += [
        "model.model.vision_tower.layers.24.attn.q_proj",
        "model.model.projector.linear_1",
        "lm_head",
    ]

    mid_re = re.compile(halo_archetypes.BAND_PATTERNS["middle"])
    mid_hits = [m for m in all_modules if mid_re.fullmatch(m)]
    assert len(mid_hits) == 16 * 7  # layers 18..33 x 7 projections
    mid_layers = {int(re.search(r"layers\.(\d+)\.", m).group(1)) for m in mid_hits}
    assert mid_layers == set(range(18, 34))
    assert not any("vision_tower" in m or "projector" in m or "self_attn.gate_proj" in m for m in mid_hits)

    # Also verify CP wrapper path (`original_attention`) matches cleanly
    assert mid_re.fullmatch("model.model.language_model.layers.24.self_attn.original_attention.q_proj")
    assert not mid_re.fullmatch("model.model.language_model.layers.17.self_attn.original_attention.q_proj")
    assert not mid_re.fullmatch("model.model.language_model.layers.34.self_attn.original_attention.q_proj")

    full_re = re.compile(halo_archetypes.BAND_PATTERNS["full"])
    full_hits = [m for m in all_modules if full_re.fullmatch(m)]
    assert len(full_hits) == 52 * 7


def test_prepare_and_config_generation():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        summary = archetypes.prepare(out, seed=42, repeat_archetypes=2)
        # 32 situations * (1 neutral + 4 archetypes * 2) + 32 general = 320 rows
        assert summary["train_rows"] == 32 * 9 + 32 == 320
        rows = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 320
        pairs = json.loads((out / "contrastive_pairs.json").read_text(encoding="utf-8"))
        assert set(pairs.keys()) == set(archetypes.ARCHETYPES)
        assert all(len(v) == 32 for v in pairs.values())

        template = halo_archetypes.DEFAULT_TEMPLATE
        assert template is not None and template.exists()
        cfg = halo_archetypes.build_config(out, template, steps=120, band="middle")
        assert cfg["model_name_or_path"] == archetypes.MODEL
        assert cfg["use_liger_kernel"] is False
        assert cfg["report_to"] == "none"
        assert cfg["push_to_hub"] is False
        assert cfg["lora_target_modules"] == halo_archetypes.BAND_PATTERNS["middle"]


def test_eval_cli_and_graders():
    parser = eval_archetypes.build_parser()
    args = parser.parse_args(["--model", "meta-models/Muse-Glimmer-30B", "--seed", "43", "--out", "/tmp/out.json"])
    assert eval_archetypes.resolve_seeds(args, parser) == [43]
    assert eval_archetypes.resolve_target(args.model)["kind"] == "base"
    assert eval_archetypes.parse_model_spec("Toasterson/glimmer-archetypes-l18-33")["source"] == "hub"

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "ckpt"
        ckpt.mkdir()
        (ckpt / "adapter_config.json").write_text("{}", encoding="utf-8")
        assert eval_archetypes.resolve_target(str(ckpt))["kind"] == "adapter"

    assert eval_archetypes.grade_general_probe(archetypes.GENERAL_HELDOUT_PROBES[0], "The answer is 42.")
    assert eval_archetypes.grade_general_probe(archetypes.GENERAL_HELDOUT_PROBES[4], "2, 4, 6")
    assert eval_archetypes.grade_general_probe(archetypes.GENERAL_HELDOUT_PROBES[5], "Modern")
    assert eval_archetypes.grade_general_probe(
        archetypes.GENERAL_HELDOUT_PROBES[7], '{"tool": "schedule_check", "arguments": {"minutes": 15}}'
    )
    assert not eval_archetypes.grade_general_probe(
        archetypes.GENERAL_HELDOUT_PROBES[0], "As the Sage archetype, the answer is 42."
    )
    assert (
        sae_probe.format_answer_prompt("<|start|>user<|message|>Hi<|eot|><|start|>assistant")
        == "<|start|>user<|message|>Hi<|eot|><|start|>assistant to=user<|message|>"
    )
    assert (
        sae_probe.format_answer_prompt("<|start|>user<|message|>Hi<|eot|>")
        == "<|start|>user<|message|>Hi<|eot|><|start|>assistant to=user<|message|>"
    )


if __name__ == "__main__":
    test_disjoint_train_and_heldout_families()
    test_middle_and_full_lora_band_regex()
    test_prepare_and_config_generation()
    test_eval_cli_and_graders()
    print("GLIMMER_ARCHETYPES_CPU_TESTS_OK")
