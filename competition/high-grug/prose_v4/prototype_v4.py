"""High Grug v0.4 codec: 5,125 1-to-1 signs, 14 lossless Super-Glyph macros, and 4 Egyptian Semantic-ID classifiers."""

import unicodedata

VERSION = "hg-s-prose-v0.4"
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

# Atomic grammar forms (26) + 4 Egyptian determinative classifiers (Semantic IDs)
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
    # Hierarchical Factored Semantic IDs (TIGER / RQ-VAE + Egyptian determinatives)
    "cls-place": ("𓊖", 1),   # O049 town/place determinative
    "cls-person": ("𓀀", 1),  # A001 seated man determinative
    "cls-vessel": ("𓎸", 1),  # W009 vessel determinative
    "cls-device": ("𓍿", 1),  # V013 device/instrument determinative
}

# Lossless Super-Glyph Macros (SuperBPE / BoundlessBPE applied to semantic operator trees)
MACROS = {
    "if-not": ("𓆇", 2),
    "if-not-carry": ("𓊝", 3),
    "if-not-powers": ("𓊯", 3),
    "must-store": ("𓉕", 3),
    "must-store-count": ("𓉖", 4),
    "must-send-word": ("𓂾", 1),
    "forbid-before": ("𓂜", 2),
    "forbid-dispatch-before": ("𓊜", 2),
    "must-carry": ("𓂼", 2),
    "must-open": ("𓃺", 2),
    "must-guard": ("𓎄", 2),
    "must-give": ("𓂟", 3),
    "metaphor-carry": ("𓂽", 2),
    "metaphor-speaks": ("𓆔", 2),
}

# Semantic gloss map for all 67 active signs (used by asymmetric FVT/FOCUS initialization)
GLOSS_MAP = {
    # 23 Concepts
    "𓇳": "sun", "𓈗": "river", "𓏛": "scribe", "𓊡": "wind",
    "𓂋": "name", "𓊛": "boat", "𓋞": "grain", "𓉐": "storehouse", "𓄫": "dawn",
    "𓇹": "moon", "𓇯": "sky", "𓇼": "star", "𓇰": "night",
    "𓈙": "pond", "𓈐": "path", "𓄣": "heart", "𓏏": "bread",
    "𓏌": "oil", "𓊮": "flame", "𓊁": "gate", "𓀸": "keeper",
    "\ue120": "battery", "\ue121": "emergency light",
    # 26 Atomic forms
    "\ue100": "poem verse", "\ue101": "ledger instruction", "\ue102": "end stop",
    "\ue103": "quote literal", "\ue104": "end quote", "\ue105": "escape",
    "𓈍": "rises above", "𓄔": "listens to", "𓂻": "carry",
    "\ue106": "store record", "\ue107": "if condition", "\ue108": "not no",
    "\ue109": "metaphor figure", "\ue10a": "must require", "\ue10b": "count number unit",
    "\ue10c": "letter message", "\ue10d": "to addressee", "\ue10e": "send word report",
    "\ue10f": "before time", "\ue110": "dispatch send", "\ue111": "powers energy",
    "𓁹": "watches observes", "𓂞": "gives delivers", "𓆓": "speaks says",
    "𓃹": "opens unbars", "𓎃": "guards protects",
    # 4 Egyptian Semantic-ID Classifiers
    "𓊖": "place location", "𓀀": "person worker",
    "𓎸": "vessel container", "𓍿": "device instrument",
    # 14 Super-Glyph Macros
    "𓆇": "if not",
    "𓊝": "if not carry",
    "𓊯": "if not power",
    "𓉕": "must store record",
    "𓉖": "must record count store",
    "𓂾": "must send word",
    "𓂜": "must not before",
    "𓊜": "do not dispatch before",
    "𓂼": "must carry",
    "𓃺": "must open",
    "𓎄": "must guard",
    "𓂟": "must give",
    "𓂽": "metaphor carry figure",
    "𓆔": "metaphor speaks figure",
}

GENRES = ("poem", "ledger", "letter")
CLASSIFIERS = ("cls-place", "cls-person", "cls-vessel", "cls-device")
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


def encode_expression(expression, use_macros=True):
    if isinstance(expression, str):
        if expression in CONCEPTS:
            return CONCEPTS[expression]
        start, end, escape = (FORMS[key][0] for key in ("literal", "literal-end", "escape"))
        return start + "".join(escape + char if char in {end, escape} else char for char in expression) + end

    name, *args = expression
    if use_macros:
        # Deepest-match canonical contraction into lossless Super-Glyph Macros
        if name == "if" and len(args) == 2 and isinstance(args[0], (tuple, list)) and args[0][0] == "not":
            inner = args[0][1]
            if isinstance(inner, (tuple, list)) and inner[0] == "carry" and len(inner) == 3:
                return MACROS["if-not-carry"][0] + "".join(encode_expression(x, True) for x in (inner[1], inner[2], args[1]))
            if isinstance(inner, (tuple, list)) and inner[0] == "powers" and len(inner) == 3:
                return MACROS["if-not-powers"][0] + "".join(encode_expression(x, True) for x in (inner[1], inner[2], args[1]))
            return MACROS["if-not"][0] + encode_expression(inner, True) + encode_expression(args[1], True)

        if name == "must" and len(args) == 1 and isinstance(args[0], (tuple, list)):
            sub = args[0]
            if sub[0] == "store" and len(sub) == 4:
                item = sub[3]
                if isinstance(item, (tuple, list)) and item[0] == "count" and len(item) == 3:
                    return MACROS["must-store-count"][0] + "".join(
                        encode_expression(x, True) for x in (sub[1], sub[2], item[1], item[2])
                    )
                return MACROS["must-store"][0] + "".join(encode_expression(x, True) for x in sub[1:])
            if sub[0] == "send-word" and len(sub) == 2:
                return MACROS["must-send-word"][0] + encode_expression(sub[1], True)
            if sub[0] == "carry" and len(sub) == 3:
                return MACROS["must-carry"][0] + encode_expression(sub[1], True) + encode_expression(sub[2], True)
            if sub[0] == "opens" and len(sub) == 3:
                return MACROS["must-open"][0] + encode_expression(sub[1], True) + encode_expression(sub[2], True)
            if sub[0] == "guards" and len(sub) == 3:
                return MACROS["must-guard"][0] + encode_expression(sub[1], True) + encode_expression(sub[2], True)
            if sub[0] == "gives" and len(sub) == 4:
                return MACROS["must-give"][0] + "".join(encode_expression(x, True) for x in sub[1:])
            if sub[0] == "not" and len(sub) == 2 and isinstance(sub[1], (tuple, list)) and sub[1][0] == "before" and len(sub[1]) == 3:
                act, when = sub[1][1], sub[1][2]
                if isinstance(act, (tuple, list)) and act[0] == "dispatch" and len(act) == 2:
                    return MACROS["forbid-dispatch-before"][0] + encode_expression(act[1], True) + encode_expression(when, True)
                return MACROS["forbid-before"][0] + encode_expression(act, True) + encode_expression(when, True)

        if name == "metaphor" and len(args) == 1 and isinstance(args[0], (tuple, list)):
            sub = args[0]
            if sub[0] == "carry" and len(sub) == 3:
                return MACROS["metaphor-carry"][0] + encode_expression(sub[1], True) + encode_expression(sub[2], True)
            if sub[0] == "speaks" and len(sub) == 3:
                return MACROS["metaphor-speaks"][0] + encode_expression(sub[1], True) + encode_expression(sub[2], True)

    char, arity = FORMS[name]
    if len(args) != arity:
        raise ValueError(f"{name} takes {arity} arguments")
    return char + "".join(encode_expression(arg, use_macros) for arg in args)


def encode_document(mode, clauses, use_macros=True):
    if mode not in GENRES:
        raise ValueError(f"Unknown genre: {mode}")
    return FORMS[mode][0] + "".join(encode_expression(clause, use_macros) for clause in clauses) + FORMS["end"][0]


def _expand_macro(kind, operands):
    if kind == "if-not":
        return ("if", ("not", operands[0]), operands[1])
    if kind == "if-not-carry":
        return ("if", ("not", ("carry", operands[0], operands[1])), operands[2])
    if kind == "if-not-powers":
        return ("if", ("not", ("powers", operands[0], operands[1])), operands[2])
    if kind == "must-store":
        return ("must", ("store", operands[0], operands[1], operands[2]))
    if kind == "must-store-count":
        return ("must", ("store", operands[0], operands[1], ("count", operands[2], operands[3])))
    if kind == "must-send-word":
        return ("must", ("send-word", operands[0]))
    if kind == "forbid-before":
        return ("must", ("not", ("before", operands[0], operands[1])))
    if kind == "forbid-dispatch-before":
        return ("must", ("not", ("before", ("dispatch", operands[0]), operands[1])))
    if kind == "must-carry":
        return ("must", ("carry", operands[0], operands[1]))
    if kind == "must-open":
        return ("must", ("opens", operands[0], operands[1]))
    if kind == "must-guard":
        return ("must", ("guards", operands[0], operands[1]))
    if kind == "must-give":
        return ("must", ("gives", operands[0], operands[1], operands[2]))
    if kind == "metaphor-carry":
        return ("metaphor", ("carry", operands[0], operands[1]))
    if kind == "metaphor-speaks":
        return ("metaphor", ("speaks", operands[0], operands[1]))
    raise ValueError(f"Unknown macro: {kind}")


def decode_document(wire):
    concepts = {char: name for name, char in CONCEPTS.items()}
    forms = {char: (name, arity, False) for name, (char, arity) in FORMS.items()}
    forms.update({char: (name, arity, True) for name, (char, arity) in MACROS.items()})
    if len(wire) < 3 or wire[0] not in {FORMS[genre][0] for genre in GENRES} or wire[-1] != FORMS["end"][0]:
        raise ValueError("Invalid document framing")

    def read_expression(cursor, depth):
        if cursor >= len(wire) - 1 or depth > 32:
            raise ValueError("Truncated or too deeply nested expression")
        char = wire[cursor]
        cursor += 1
        if char in concepts:
            return concepts[char], cursor
        kind, arity, is_macro = forms.get(char, (None, None, False))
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
        operands = []
        for _ in range(arity):
            item, cursor = read_expression(cursor, depth + 1)
            operands.append(item)
        if is_macro:
            return _expand_macro(kind, operands), cursor
        return tuple([kind, *operands]), cursor

    cursor = 1
    clauses = []
    while cursor < len(wire) - 1:
        item, cursor = read_expression(cursor, 0)
        if not isinstance(item, tuple):
            raise ValueError("A document requires predicate clauses")
        clauses.append(item)
    return forms[wire[0]][0], tuple(clauses)
