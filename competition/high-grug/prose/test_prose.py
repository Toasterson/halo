"""CPU verification tests for High Grug prose v0.3 codec, inventory, and corpus."""

import json
import sys
import tempfile
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import corpus  # noqa: E402
import prototype  # noqa: E402


def test_inventory_matches_pinned_glyphs():
    glyphs = json.loads((HERE / "glyphs.json").read_text(encoding="utf-8"))
    assert len(glyphs) == 5125
    assert len(set(glyphs)) == 5125
    assert all(isinstance(ch, str) and len(ch) == 1 for ch in glyphs)
    if unicodedata.unidata_version == "16.0.0":
        entries = [ch for ch, _, _ in prototype.inventory()]
        assert entries == glyphs


def test_active_lexicon_collision_free():
    concept_signs = list(prototype.CONCEPTS.values())
    form_signs = [sign for sign, _ in prototype.FORMS.values()]
    all_signs = concept_signs + form_signs
    assert len(all_signs) == len(set(all_signs)) == 49
    glyph_set = set(json.loads((HERE / "glyphs.json").read_text(encoding="utf-8")))
    assert set(all_signs) <= glyph_set


def test_codec_round_trip_and_rejections():
    for row in corpus.HELD_OUT:
        wire = prototype.encode_document(row["genre"], row["clauses"])
        assert prototype.decode_document(wire) == (row["genre"], row["clauses"])

    # Escaping reserved literal markers
    tricky = f"a{prototype.FORMS['literal-end'][0]}b{prototype.FORMS['escape'][0]}c"
    wire = prototype.encode_document("letter", (("address", tricky),))
    assert prototype.decode_document(wire) == ("letter", (("address", tricky),))

    # Reject malformed framing and truncated predicates
    for bad in ("", "abc", prototype.FORMS["poem"][0] + prototype.FORMS["rises"][0] + prototype.FORMS["end"][0]):
        try:
            prototype.decode_document(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for malformed wire: {bad!r}")


def test_corpus_disjointness_and_coverage():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        corpus.prepare(out)
        rows = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows) >= 5000
        heldout_packets = {prototype.encode_document(r["genre"], r["clauses"]) for r in corpus.HELD_OUT}

        reply_genres_single = set()
        reply_genres_all = set()
        for row in rows:
            raw = json.dumps(row, ensure_ascii=False)
            for forbidden in corpus.FORBIDDEN_LITERALS:
                assert forbidden not in raw, f"Forbidden literal leaked: {forbidden}"
            msgs = row["messages"]
            if msgs[0]["role"] == "system" and msgs[0]["content"] == corpus.PROMPTS["encode"]:
                assert msgs[-1]["content"] not in heldout_packets
            if msgs[0]["role"] == "system" and msgs[0]["content"] == corpus.PROMPTS["reply"]:
                g, clauses = prototype.decode_document(msgs[1]["content"])
                reply_genres_all.add(g)
                if len(clauses) == 1:
                    reply_genres_single.add(g)

        assert reply_genres_all == {"poem", "ledger", "letter"}
        assert reply_genres_single == {"poem", "ledger"}


if __name__ == "__main__":
    test_inventory_matches_pinned_glyphs()
    test_active_lexicon_collision_free()
    test_codec_round_trip_and_rejections()
    test_corpus_disjointness_and_coverage()
    print("HIGH_GRUG_PROSE_CPU_TESTS_OK")
