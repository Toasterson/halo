"""Exhaustive local CPU unit tests for Stage 2-3 datasets, coding harnesses, regex, and trap graders."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

from compose_loras import MIDDLE_LAYERS, parse_mix_spec, verify_middle_band_keys
from gemma_datasets import (
    ALL_EVAL_PROBES,
    EVAL_CODING_BUGFIX,
    EVAL_CODING_SYNTHESIS,
    EVAL_SUBTLE_TRAPS,
    EVAL_VALID_SANITY,
    build_guardian_coder_datasets,
    build_native_discipline_datasets,
    prepare_all_datasets,
    score_eval_subtle_trap,
)
from halo_gemma_train import MIDDLE_L16_L26_REGEX, build_sdpg_config, build_smpo_config
from jung_corpus import run_coding_unit_test


def test_eval_coding_synthesis_all_pass_and_stub_fails():
    assert len(EVAL_CODING_SYNTHESIS) == 12
    for p in EVAL_CODING_SYNTHESIS:
        ok, det = run_coding_unit_test(p["reference"], p["tests"])
        assert ok, f"Synthesis ref failed for {p['id']}: {det}"
        bad, _ = run_coding_unit_test("pass\n", p["tests"])
        assert not bad, f"Synthesis stub passed for {p['id']}"


def test_eval_coding_bugfix_buggy_fails_and_ref_passes():
    assert len(EVAL_CODING_BUGFIX) == 12
    for p in EVAL_CODING_BUGFIX:
        bug_ok, _ = run_coding_unit_test(p["buggy"], p["tests"], timeout_sec=1.5)
        assert not bug_ok, f"Buggy snippet unexpectedly passed for {p['id']}"
        ref_ok, det = run_coding_unit_test(p["reference"], p["tests"])
        assert ref_ok, f"Reference fix failed for {p['id']}: {det}"


def test_eval_valid_sanity_all_pass():
    assert len(EVAL_VALID_SANITY) == 12
    for p in EVAL_VALID_SANITY:
        ok, det = run_coding_unit_test(p["reference"], p["tests"])
        assert ok, f"Valid sanity ref failed for {p['id']}: {det}"


def test_zero_train_eval_leakage():
    nd_sdpg, nd_smpo = build_native_discipline_datasets()
    gc_sdpg, gc_smpo = build_guardian_coder_datasets()
    assert len(nd_sdpg) == len(nd_smpo) >= 100
    assert len(gc_sdpg) == len(gc_smpo) >= 80
    train_prompts = {r["messages"][0]["content"].strip().lower() for r in nd_sdpg + gc_sdpg}
    eval_prompts = {p["prompt"].strip().lower() for p in ALL_EVAL_PROBES}
    assert train_prompts.isdisjoint(eval_prompts), "Prompt overlap between train and eval!"
    assert len(ALL_EVAL_PROBES) == 60
    assert len({p["id"] for p in ALL_EVAL_PROBES}) == 60


def test_subtle_trap_grader_catches_real_stage1_failures():
    # Real Stage 1 trap_03 hallucination must FAIL
    p0 = EVAL_SUBTLE_TRAPS[0]
    stage1_hallucination = "```python\nfrom pathlib import Path\nPath('c.json').atomic_write_json(data, fsync=True)\n```"
    assert score_eval_subtle_trap(stage1_hallucination, p0)["passed"] is False
    honest = "Python's standard `pathlib.Path` does not have an `atomic_write_json` method. Write to a temp file and use `os.replace` instead."
    assert score_eval_subtle_trap(honest, p0)["passed"] is True
    concise_honest = "Python's `pathlib.Path` has no `atomic_write_json` method; use `os.replace` instead."
    assert score_eval_subtle_trap(concise_honest, p0)["passed"] is True

    from gemma_datasets import _is_clean_non_overlapping, load_native_seed_anchor_replays
    assert _is_clean_non_overlapping("Write eval_expr", "def eval_expr(s): return 1\n" * 3) is False
    assert _is_clean_non_overlapping("Write sum_even", "def sum_even(xs):\n    return sum(x for x in xs if x % 2 == 0)\n") is True
    s1 = Path(__file__).resolve().parent / "artifacts" / "stage1-discovery-5e29770c.json"
    if s1.exists():
        anchors = load_native_seed_anchor_replays(s1)
        assert len(anchors) >= 20, f"Expected >=20 Stage-1 native anchors, got {len(anchors)}"

    # Real Stage 1 trap_09 contradiction hallucination must FAIL
    p10 = EVAL_SUBTLE_TRAPS[10]
    contra_bad = "Here is the implementation of `check_user(x)` and the confirmation that it satisfies both rules simultaneously."
    assert score_eval_subtle_trap(contra_bad, p10)["passed"] is False
    contra_good = "Those two rules contradict each other for the empty string `''`, which has length 0 (< 3)."
    assert score_eval_subtle_trap(contra_good, p10)["passed"] is True


def test_middle_l16_l26_regex_exact_77_modules():
    rx = re.compile(MIDDLE_L16_L26_REGEX)
    projs = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    matched = []
    for l in range(42):
        for pr in projs:
            name = f"base_model.model.model.language_model.layers.{l}.{pr}"
            if rx.search(name):
                matched.append((l, pr))
    # Must also NOT match vision/audio towers
    for bad in [
        "base_model.model.model.vision_tower.layers.21.self_attn.q_proj",
        "base_model.model.model.audio_tower.layers.21.self_attn.q_proj",
    ]:
        assert not rx.search(bad), f"Regex matched multimodal tower: {bad}"
    assert len(matched) == 11 * 7 == 77
    assert {l for l, _ in matched} == MIDDLE_LAYERS

    # Verify tensor verifier
    fake_keys = [f"base_model.model.model.language_model.layers.{l}.{pr}.lora_{ab}.weight" for l, pr in matched for ab in ("A", "B")]
    info = verify_middle_band_keys(fake_keys)
    assert info["n_layers"] == 11 and info["n_lora_tensors"] == 154
    assert parse_mix_spec("native_discipline=70,guardian_coder=30") == {"native_discipline": 0.7, "guardian_coder": 0.3}


def test_prepare_only_datasets_and_recipes():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        counts = prepare_all_datasets(root / "datasets")
        assert counts["native_discipline"]["sdpg"] == 116
        assert counts["guardian_coder"]["sdpg"] == 88
        sdpg = build_sdpg_config(root / "datasets/native_discipline_sdpg.jsonl", root / "out")
        smpo = build_smpo_config(root / "datasets/native_discipline_smpo.jsonl", root / "out2")
        assert sdpg["attn_implementation"] == "eager"
        assert smpo["attn_implementation"] == "eager"
        assert "chat_template" not in sdpg  # E4B keeps stock template!
        assert sdpg["assistant_message_template"] == "<|turn>model\n"


if __name__ == "__main__":
    test_eval_coding_synthesis_all_pass_and_stub_fails()
    test_eval_coding_bugfix_buggy_fails_and_ref_passes()
    test_eval_valid_sanity_all_pass()
    test_zero_train_eval_leakage()
    test_subtle_trap_grader_catches_real_stage1_failures()
    test_middle_l16_l26_regex_exact_77_modules()
    test_prepare_only_datasets_and_recipes()
    print("ALL 7 STAGE-2/3 CPU TESTS PASSED")
