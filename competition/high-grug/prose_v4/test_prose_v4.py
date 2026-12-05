"""CPU verification tests for High Grug v0.4 (67 active signs, Super-Glyph macros, Semantic IDs, disjointness)."""

import json
import sys
import tempfile
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import corpus_v4  # noqa: E402
import evaluate_prose_v4  # noqa: E402
import prototype_v4  # noqa: E402


def _glyphs_path():
    p = HERE / "glyphs.json"
    return p if p.exists() else HERE.parent / "prose" / "glyphs.json"


def test_67_active_signs_collision_free():
    glyphs = json.loads(_glyphs_path().read_text(encoding="utf-8"))
    assert len(glyphs) == 5125 and len(set(glyphs)) == 5125
    if unicodedata.unidata_version == "16.0.0":
        assert [ch for ch, _, _ in prototype_v4.inventory()] == glyphs
    all_signs = (
        list(prototype_v4.CONCEPTS.values())
        + [s for s, _ in prototype_v4.FORMS.values()]
        + [s for s, _ in prototype_v4.MACROS.values()]
    )
    assert len(all_signs) == len(set(all_signs)) == 67
    assert set(all_signs) <= set(glyphs)
    assert set(prototype_v4.GLOSS_MAP.keys()) == set(all_signs)


def test_macro_lossless_round_trip():
    for row in corpus_v4.HELD_OUT:
        w_atomic = prototype_v4.encode_document(row["genre"], row["clauses"], use_macros=False)
        w_macro = prototype_v4.encode_document(row["genre"], row["clauses"], use_macros=True)
        assert prototype_v4.decode_document(w_atomic) == (row["genre"], row["clauses"])
        assert prototype_v4.decode_document(w_macro) == (row["genre"], row["clauses"])
        assert len(w_macro) <= len(w_atomic)


def test_corpus_disjointness_and_zero_shot_semantic_ids():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        corpus_v4.prepare(out)
        rows = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows) >= 6000
        heldout_packets = {prototype_v4.encode_document(r["genre"], r["clauses"], use_macros=True) for r in corpus_v4.HELD_OUT}
        seen_classifiers = set()
        for row in rows:
            raw = json.dumps(row, ensure_ascii=False)
            for forbidden in corpus_v4.FORBIDDEN_LITERALS:
                assert forbidden not in raw, f"Forbidden literal leaked: {forbidden}"
            msgs = row["messages"]
            if msgs[0]["role"] == "system" and msgs[0]["content"] == corpus_v4.PROMPTS["encode"]:
                assert msgs[-1]["content"] not in heldout_packets
            if msgs[0]["role"] == "system" and msgs[0]["content"] == corpus_v4.PROMPTS["read"]:
                data = json.loads(msgs[-1]["content"])
                def walk(node):
                    if isinstance(node, list) and node:
                        if isinstance(node[0], str) and node[0].startswith("cls-"):
                            seen_classifiers.add(node[0])
                            assert (node[0], node[1]) not in corpus_v4.FORBIDDEN_SEMANTIC_IDS
                        for ch in node:
                            walk(ch)
                walk(data["clauses"])
        assert seen_classifiers == set(prototype_v4.CLASSIFIERS)


def test_eval_cli_and_target_resolution():
    glyphs = json.loads(_glyphs_path().read_text(encoding="utf-8"))
    parser = evaluate_prose_v4.build_parser()

    args = parser.parse_args(["--model", "openai/gpt-oss-20b", "--seed", "43", "--out", "/tmp/out.json"])
    assert evaluate_prose_v4.resolve_seeds(args, parser) == [43]
    assert evaluate_prose_v4.resolve_target(args.model, glyphs)["kind"] == "base"
    assert evaluate_prose_v4.parse_model_spec("Toasterson/high-grug-v04")["source"] == "hub"

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        adapter_dir = root / "adapter"
        adapter_dir.mkdir()
        (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
        assert evaluate_prose_v4.resolve_target(str(adapter_dir), glyphs)["kind"] == "adapter"


if __name__ == "__main__":
    test_67_active_signs_collision_free()
    test_macro_lossless_round_trip()
    test_corpus_disjointness_and_zero_shot_semantic_ids()
    test_eval_cli_and_target_resolution()
    print("HIGH_GRUG_PROSE_V4_CPU_TESTS_OK")
