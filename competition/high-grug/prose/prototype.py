"""Build and verify an HG-S tokenizer candidate and a small literary grammar."""

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

from tokenizers import AddedToken, Tokenizer

VERSION = "hg-s-prose-v0.2"
BLOCKS = {"sign": ((0x13000, 0x1342F), (0x13460, 0x143FF)), "layout": ((0x13430, 0x1345F),)}
CONCEPTS = {
    "sun": "𓇳", "river": "𓈗", "scribe": "𓏛", "wind": "𓊡",
    "name": "𓂋", "boat": "𓊛", "grain": "𓋞", "storehouse": "𓉐", "dawn": "𓄫",
    "moon": "𓇹", "sky": "𓇯", "star": "𓇼", "night": "𓇰",
    "pond": "𓈙", "path": "𓈐", "heart": "𓄣", "bread": "𓏏",
    "oil": "𓏌", "flame": "𓊮", "gate": "𓊁", "keeper": "𓀸",
}
MODERN_CONCEPTS = {
    "battery": ("\ue120", "hg:electrical-battery"),
    "emergency-light": ("\ue121", "hg:emergency-light"),
}
CONCEPTS.update({name: mark for name, (mark, _) in MODERN_CONCEPTS.items()})
# These are engineered readings; Unicode sign identity does not certify a historical gloss.
FORMS = {
    "poem": ("\ue100", None), "ledger": ("\ue101", None), "end": ("\ue102", None),
    "literal": ("\ue103", None), "literal-end": ("\ue104", None), "escape": ("\ue105", None),
    "rises": ("𓈍", 2), "listens": ("𓄔", 2), "carry": ("𓂻", 2),
    "store": ("\ue106", 3), "if": ("\ue107", 2), "not": ("\ue108", 1),
    "metaphor": ("\ue109", 1), "must": ("\ue10a", 1), "count": ("\ue10b", 2),
    "letter": ("\ue10c", None), "address": ("\ue10d", 1), "send-word": ("\ue10e", 1),
    "before": ("\ue10f", 2), "dispatch": ("\ue110", 1), "powers": ("\ue111", 2),
    "watches": ("𓁹", 2), "gives": ("𓂞", 3), "speaks": ("𓆓", 2),
    "opens": ("𓃹", 2), "guards": ("𓎃", 2),
}
GENRES = ("poem", "ledger", "letter")
MODEL_ROWS = 201088

EXAMPLES = (
    (
        "poem", "Song at first light",
        "The sun rises over the river.\nThe scribe listens to the wind.\nThe river carries a name.",
        "Sun rises over river.\nScribe listens to wind.\nRiver carries a name.",
        (("rises", "sun", "river"), ("listens", "scribe", "wind"), ("metaphor", ("carry", "river", "name"))),
    ),
    (
        "ledger", "A granary instruction",
        "If the boat does not carry grain, the scribe must record a count of 0 sacks in the storehouse.",
        "If boat carries no grain, scribe must record 0 sacks in storehouse.",
        (("if", ("not", ("carry", "boat", "grain")), ("must", ("store", "scribe", "storehouse", ("count", "0", "sacks")))),),
    ),
    (
        "letter", "Letter to Merit",
        "To Merit: The boat must carry grain. If the river rises above the storehouse, the scribe must send word. Do not dispatch the boat before dawn.",
        "To Merit: Boat must carry grain. If river rises above storehouse, scribe must send word. Never dispatch boat before dawn.",
        (
            ("address", "Merit"), ("must", ("carry", "boat", "grain")),
            ("if", ("rises", "river", "storehouse"), ("must", ("send-word", "scribe"))),
            ("must", ("not", ("before", ("dispatch", "boat"), "dawn"))),
        ),
    ),
    (
        "ledger", "A modern exception",
        "If the battery does not power the emergency light, the scribe must send word.",
        "If battery fails to power emergency light, scribe must send word.",
        (("if", ("not", ("powers", "battery", "emergency-light")), ("must", ("send-word", "scribe"))),),
    ),
)


def inventory():
    if unicodedata.unidata_version != "16.0.0":
        raise ValueError("Use Unicode 16.0.0 to preserve this allocation")
    for kind, spans in BLOCKS.items():
        for low, high in spans:
            for point in range(low, high + 1):
                char = chr(point)
                if name := unicodedata.name(char, ""):
                    yield char, kind, name
    for name, (char, _) in FORMS.items():
        if unicodedata.category(char) == "Co":
            yield char, "engineering-control", name
    for char, concept_id in MODERN_CONCEPTS.values():
        yield char, "modern-concept", concept_id


def encode_expression(expression):
    if isinstance(expression, str):
        if expression in CONCEPTS:
            return CONCEPTS[expression]
        start, end, escape = (FORMS[key][0] for key in ("literal", "literal-end", "escape"))
        return start + "".join(escape + char if char in {end, escape} else char for char in expression) + end
    name, *args = expression
    char, arity = FORMS[name]
    if len(args) != arity:
        raise ValueError(f"{name} takes {arity} arguments")
    return char + "".join(encode_expression(arg) for arg in args)


def encode_document(mode, clauses):
    if mode not in GENRES:
        raise ValueError(f"Unknown genre: {mode}")
    return FORMS[mode][0] + "".join(encode_expression(clause) for clause in clauses) + FORMS["end"][0]


def decode_document(wire):
    concepts = {char: name for name, char in CONCEPTS.items()}
    forms = {char: (name, arity) for name, (char, arity) in FORMS.items()}
    if len(wire) < 3 or wire[0] not in {FORMS[genre][0] for genre in GENRES} or wire[-1] != FORMS["end"][0]:
        raise ValueError("Invalid document framing")

    def read_expression(cursor, depth):
        if cursor >= len(wire) - 1 or depth > 32:
            raise ValueError("Truncated or too deeply nested expression")
        char = wire[cursor]
        cursor += 1
        if char in concepts:
            return concepts[char], cursor
        kind, arity = forms.get(char, (None, None))
        if kind == "literal":
            value = []
            while cursor < len(wire) - 1:
                part = wire[cursor]
                cursor += 1
                if part == FORMS["literal-end"][0]:
                    return "".join(value), cursor
                if part == FORMS["escape"][0]:
                    if cursor >= len(wire) - 1 or wire[cursor] not in (FORMS["escape"][0], FORMS["literal-end"][0]):
                        raise ValueError("Invalid escape")
                    part = wire[cursor]
                    cursor += 1
                value.append(part)
            raise ValueError("Unclosed literal")
        if arity is None:
            raise ValueError(f"Unexpected sign U+{ord(char):04X}")
        fields = [kind]
        for _ in range(arity):
            item, cursor = read_expression(cursor, depth + 1)
            fields.append(item)
        return tuple(fields), cursor

    cursor = 1
    clauses = []
    while cursor < len(wire) - 1:
        item, cursor = read_expression(cursor, 0)
        if not isinstance(item, tuple):
            raise ValueError("A document requires predicate clauses")
        clauses.append(item)
    return forms[wire[0]][0], tuple(clauses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock_tokenizer", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stock = Tokenizer.from_file(str(args.stock_tokenizer))
    native = Tokenizer.from_file(str(args.stock_tokenizer))
    entries = list(inventory())
    native.add_tokens([AddedToken(sign, normalized=False, special=False) for sign, _, _ in entries])
    for sign, _, _ in entries:
        ids = native.encode(sign, add_special_tokens=False).ids
        if len(ids) != 1 or native.decode(ids) != sign:
            raise ValueError(f"U+{ord(sign):04X} failed an isolated round trip")
    joined = "".join(sign for sign, _, _ in entries)
    mixed = f"Start: {joined}; end."
    packed = native.encode(joined, add_special_tokens=False).ids
    if len(packed) != len(entries) or len(set(packed)) != len(entries) or native.decode(packed) != joined:
        raise ValueError("Adjacent signs do not preserve one-to-one token identity")
    mixed_ids = native.encode(mixed, add_special_tokens=False).ids
    allocated = set(packed)
    if native.decode(mixed_ids) != mixed or [token for token in mixed_ids if token in allocated] != packed:
        raise ValueError("Mixed prose and signs changed the token mapping")
    for text in ("<|start|>assistant<|channel|>analysis<|message|>", "An ordinary English sentence."):
        if native.encode(text, add_special_tokens=False).ids != stock.encode(text, add_special_tokens=False).ids:
            raise ValueError("Existing base tokenization changed")
    examples = []
    for mode, title, prose, concise, structure in EXAMPLES:
        wire = encode_document(mode, structure)
        if decode_document(wire) != (mode, structure):
            raise ValueError("Semantic round trip failed")
        examples.append({
            "title": title, "genre": mode, "english": prose, "concise_english": concise,
            "wire": wire, "structure": structure,
            "english_bpe_tokens": len(stock.encode(prose, add_special_tokens=False).ids),
            "concise_english_bpe_tokens": len(stock.encode(concise, add_special_tokens=False).ids),
            "wire_native_tokens": len(native.encode(wire, add_special_tokens=False).ids),
            "wire_stock_tokens": len(stock.encode(wire, add_special_tokens=False).ids),
        })
    summary = {
        "profile": VERSION, "unicode": unicodedata.unidata_version,
        "base_sha256": hashlib.sha256(args.stock_tokenizer.read_bytes()).hexdigest(),
        "stock_tokenizer_size": stock.get_vocab_size(), "base_model_rows": MODEL_ROWS,
        "candidate_tokenizer_size": native.get_vocab_size(),
        "minimum_rows_to_add": max(0, native.get_vocab_size() - MODEL_ROWS),
        "counts": {kind: sum(record[1] == kind for record in entries) for kind in
                   (*BLOCKS, "engineering-control", "modern-concept")},
        "examples": examples,
    }
    native.save(str(args.out / "tokenizer.json"))
    (args.out / "inventory.json").write_text(json.dumps([
        {"glyph": sign, "unicode": f"U+{ord(sign):04X}", "kind": kind, "name": name, "token_id": token}
        for (sign, kind, name), token in zip(entries, packed, strict=True)
    ], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.out / "verification.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    profile = {
        "profile": VERSION,
        "semantics": "Engineered prototype, not historical transcriptions",
        "display_direction": "left-to-right",
        "concepts": CONCEPTS,
        "modern_concepts": {concept_id: {"gloss": gloss, "sign": mark, "historical_equivalent": None}
                            for gloss, (mark, concept_id) in MODERN_CONCEPTS.items()},
        "forms": {name: {"sign": sign, "arity": arity} for name, (sign, arity) in FORMS.items()},
        "significant_whitespace": "Literal text only; there is no spacing inside the sign grammar",
    }
    (args.out / "profile.json").write_text(
        json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
