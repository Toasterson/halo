"""Generate a rich compositional High Grug v0.2 corpus and freeze 12 disjoint held-out cases."""

import argparse
import json
import random
from pathlib import Path

from prototype import CONCEPTS, EXAMPLES, FORMS, decode_document, encode_document

MODEL = "openai/gpt-oss-20b"
REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"

PROMPTS = {
    "encode": (
        "High Grug v0.3. Translate the English text into one canonical High Grug wire packet "
        "for the given genre. Copy unseen names, numbers, and units verbatim inside literals without leading spaces. Return only the wire."
    ),
    "read": (
        'High Grug v0.3. Decode the High Grug wire packet into JSON with keys "genre", "clauses", "english". '
        "Represent expressions as [head, operand, ...] and keep each literal as one verbatim string."
    ),
    "reply": (
        "High Grug v0.3. Reply in the same genre with a new High Grug wire packet containing only "
        "the last top-level clause, keeping any scoped condition. Return only the wire."
    ),
}

# Strictly held-out literals (never appear anywhere in training)
FORBIDDEN_LITERALS = {"Merit", "Tia", "Tia-Merit", "Kemi-Hor", "Nofret", "baskets", "amphorae", "72", "405"}

_NAME_FIRST = (
    "Ankhu", "Teti", "Khepri", "Sinuhe", "Inez", "Hori", "Djed", "Baka", "Renni", "Sobek",
    "Mena", "Paser", "Senned", "User", "Kagemni", "Ptah", "Neferu", "Ipuwer", "Henu", "Beni",
    "Ame", "Dedu", "Isi", "Keni", "Nebu", "Seta", "Rema", "Tura", "Khen", "Nadia",
    "Tarek", "Sami", "Lina", "Yusuf", "Mina", "Farid", "Salma", "Omar", "Zara", "Kamil",
    "Sia", "Lira", "Oma", "Tala", "Vera", "Kora", "Nia", "Pia", "Ria", "Zia",
    "Mery", "Ankh", "Kha", "Neb", "Tef", "Senu", "Dara", "Nura", "Sora", "Vela",
)
_NAME_SECOND = (
    "Khen", "Ra", "Ptah", "Nefer", "Ankh", "Teti", "Min", "Ka", "Hotep", "Nut",
    "Set", "La", "Ta", "Wet", "Ti", "Tu", "Sol", "Val", "Nur", "Din",
    "Re", "Maat", "Shu", "Geb", "Aten", "Hapi", "Khnum", "Thoth", "Seshat", "Wadjet",
)
# 60 single names + 420 hyphenated compound names -> forces general verbatim literal copying (no leading space, no hyphen split)
TRAIN_NAMES = tuple(
    list(_NAME_FIRST)
    + [f"{a}-{b}" for i, a in enumerate(_NAME_FIRST) for b in _NAME_SECOND[(i * 3) % len(_NAME_SECOND) : (i * 3) % len(_NAME_SECOND) + 7]]
    + [f"{a}-{b}" for a in _NAME_FIRST[:30] for b in _NAME_SECOND[-4:]]
)

# 240+ diverse real & procedural plural units (incl. -ae, -i, -es, -s endings) so the model copies ANY unseen unit verbatim
_REAL_UNITS = (
    "sacks", "jars", "measures", "loaves", "crates", "chests", "sheaves", "bolts",
    "casks", "bundles", "ingots", "planks", "tiles", "reels", "bricks", "scrolls",
    "tablets", "skins", "tubs", "pots", "trays", "bags", "kegs", "barrels",
    "bottles", "boxes", "cups", "dishes", "flasks", "goblets", "heaps", "jugs",
    "loads", "packs", "pails", "parcels", "piles", "plates", "pouches", "rolls",
    "stacks", "tins", "urns", "vials", "wedges",
    "buckets", "hampers", "satchels", "panniers", "pallets", "cartons", "packets", "canisters",
    "carafes", "flagons", "chalices", "decanters", "cruets", "ewers", "pitchers", "basins",
    "bowls", "troughs", "vats", "tanks", "drums", "bins", "hoppers", "coffers",
    "trunks", "cases", "caskets", "lockboxes", "capsules", "tubes", "cylinders", "spools",
    "spindles", "bobbins", "skeins", "coils", "hanks", "bales", "trusses", "faggots",
    "bushels", "pecks", "gallons", "quarts", "pints", "liters", "ounces", "pounds",
    "drams", "grains", "shekels", "talents", "cubits", "spans", "palms", "handfuls",
    "lanterns", "torches", "candles", "wicks", "braziers", "censers", "mirrors", "combs",
    "clasps", "pins", "needles", "awls", "chisels", "mallets", "hammers", "saws",
    "knives", "sickles", "hoes", "spades", "rakes", "yokes", "reins", "bridles",
    "ropes", "cables", "chains", "anchors", "oars", "paddles", "sails", "masts",
    "formulae", "antennae", "nebulae", "larvae", "alumnae", "lacunae", "stelae", "patellae",
    "fibulae", "scapulae", "corollae", "hyphae", "pupae", "amoebae", "minimae", "verminae",
    "radii", "fungi", "cacti", "nuclei", "alibi", "moduli", "stimuli", "termini",
    "benches", "torches", "batches", "hatches", "latches", "patches", "watches", "pouches",
    "matrices", "indices", "apices", "vortices", "calices", "codices", "helices", "radices",
)
_UNIT_STEMS = (
    "kelta", "vorin", "marla", "sarpi", "toren", "delka", "noria", "pelsa", "brina", "corva",
    "fenla", "galor", "hesta", "ilmar", "jorka", "kensa", "lumna", "melsa", "norva", "orla",
    "palko", "quira", "renka", "solma", "talva", "ulna", "velka", "werna", "xalpa", "yerna",
)
_UNIT_ENDS = ("s", "es", "ae", "i")
TRAIN_UNITS = tuple(dict.fromkeys(
    list(_REAL_UNITS)
    + [f"{s}{e}" if not (s.endswith("a") and e == "ae") else f"{s}e" for s in _UNIT_STEMS for e in _UNIT_ENDS]
))

ARTICLE_NOUNS = {"name", "star", "moon", "flame", "heart", "path", "pond", "gate", "boat"}
MASS_NOUNS = {"grain", "bread", "oil", "wind", "dawn", "night"}
ACTORS = ("scribe", "keeper")
GOODS = ("grain", "bread", "oil")
CELESTIAL = ("sun", "moon", "star", "river", "wind", "flame")
PLACES = ("river", "storehouse", "sky", "pond", "path", "gate")
POETIC_CARRIERS = ("river", "pond", "wind", "night", "sky", "moon", "path")
POETIC_THEMES = ("name", "star", "moon", "wind", "heart", "flame", "dawn", "grain")
TIMES = ("dawn", "night")

ENGLISH_RETENTION = (
    ("What is 17 plus 25?", "42."),
    ("Name the three primary colors of light.", "Red, green, and blue."),
    ("Summarize the purpose of a unit test in one sentence.",
     "A unit test verifies that a small, isolated piece of code behaves as expected."),
    ("Convert 3 hours into minutes.", "180 minutes."),
    ("What does HTTP status code 404 mean?", "It means the requested resource was not found."),
    ("List three planets in the Solar System.", "Mercury, Venus, and Earth."),
    ("Explain why version control is useful in one sentence.",
     "Version control tracks changes over time so teams can collaborate safely and roll back mistakes."),
    ("What is the capital of France?", "Paris."),
    ("If a rectangle has width 6 and height 4, what is its area?", "24."),
    ("Define 'idempotent' briefly.",
     "An operation is idempotent if applying it multiple times produces the same result as applying it once."),
    ("Write a one-sentence reminder to back up data before a migration.",
     "Always create and verify a full backup before running a schema or storage migration."),
    ("What is the freezing point of water in Celsius?", "0 degrees Celsius."),
)

HELD_OUT_ORIGINAL = tuple(
    {"suite": "original", "title": title, "genre": mode, "prose": prose, "concise": concise, "clauses": tree}
    for mode, title, prose, concise, tree in EXAMPLES
) + (
    {
        "suite": "original",
        "title": "A letter with a new name",
        "genre": "letter",
        "prose": "For Tia-Merit: do not dispatch the boat before dawn. If its battery does not power the emergency light, the scribe must send word.",
        "concise": "To Tia-Merit: no boat dispatch before dawn. If battery does not power emergency light, scribe must send word.",
        "clauses": (
            ("address", "Tia-Merit"),
            ("must", ("not", ("before", ("dispatch", "boat"), "dawn"))),
            ("if", ("not", ("powers", "battery", "emergency-light")), ("must", ("send-word", "scribe"))),
        ),
    },
    {
        "suite": "original",
        "title": "A new inventory count",
        "genre": "ledger",
        "prose": "Should the boat fail to carry grain, the scribe must enter a count of 72 baskets at the storehouse.",
        "concise": "If boat carries no grain, scribe must record 72 baskets in storehouse.",
        "clauses": (
            ("if", ("not", ("carry", "boat", "grain")),
             ("must", ("store", "scribe", "storehouse", ("count", "72", "baskets")))),
        ),
    },
)

HELD_OUT_NOVEL = (
    {
        "suite": "novel",
        "title": "Night over the pond",
        "genre": "poem",
        "prose": "The moon rises over the sky.\nThe keeper watches the pond.\nThe pond carries a star.",
        "concise": "Moon rises over sky.\nKeeper watches pond.\nPond carries star.",
        "clauses": (
            ("rises", "moon", "sky"),
            ("watches", "keeper", "pond"),
            ("metaphor", ("carry", "pond", "star")),
        ),
    },
    {
        "suite": "novel",
        "title": "Gatekeeper ledger",
        "genre": "ledger",
        "prose": "If the boat carries no oil, the keeper must enter a count of 405 amphorae at the storehouse.",
        "concise": "If boat carries no oil, keeper must record 405 amphorae in storehouse.",
        "clauses": (
            ("if", ("not", ("carry", "boat", "oil")),
             ("must", ("store", "keeper", "storehouse", ("count", "405", "amphorae")))),
        ),
    },
    {
        "suite": "novel",
        "title": "Letter to Kemi-Hor",
        "genre": "letter",
        "prose": "For Kemi-Hor: The keeper must not open the gate before dawn. The keeper must guard the storehouse.",
        "concise": "To Kemi-Hor: keeper must not open gate before dawn. Keeper must guard storehouse.",
        "clauses": (
            ("address", "Kemi-Hor"),
            ("must", ("not", ("before", ("opens", "keeper", "gate"), "dawn"))),
            ("must", ("guards", "keeper", "storehouse")),
        ),
    },
    {
        "suite": "novel",
        "title": "Bread and emergency rule",
        "genre": "letter",
        "prose": "To Nofret: The scribe must give bread to the keeper. If the battery does not power the emergency light, the keeper must open the gate.",
        "concise": "To Nofret: scribe must give bread to keeper. If battery fails to power emergency light, keeper must open gate.",
        "clauses": (
            ("address", "Nofret"),
            ("must", ("gives", "scribe", "bread", "keeper")),
            ("if", ("not", ("powers", "battery", "emergency-light")), ("must", ("opens", "keeper", "gate"))),
        ),
    },
    {
        "suite": "novel",
        "title": "Watchman's night song",
        "genre": "poem",
        "prose": "The keeper watches the path.\nAs a figure, the night speaks to the heart.",
        "concise": "Keeper watches path.\nFigure: night speaks to heart.",
        "clauses": (
            ("watches", "keeper", "path"),
            ("metaphor", ("speaks", "night", "heart")),
        ),
    },
    {
        "suite": "novel",
        "title": "Zero-oil audit",
        "genre": "ledger",
        "prose": "Should the boat fail to carry oil, the keeper must record a count of 0 amphorae in the storehouse.",
        "concise": "If boat carries no oil, keeper must record 0 amphorae in storehouse.",
        "clauses": (
            ("if", ("not", ("carry", "boat", "oil")),
             ("must", ("store", "keeper", "storehouse", ("count", "0", "amphorae")))),
        ),
    },
)

HELD_OUT = HELD_OUT_ORIGINAL + HELD_OUT_NOVEL


def messages(role, payload):
    return [
        {"role": "system", "content": PROMPTS[role]},
        {"role": "user", "content": payload},
    ]


def encoded_input(genre, prose):
    return f"Genre: {genre}\n{prose}"


def np_label(concept):
    if concept == "emergency-light":
        return "emergency light"
    return concept


def obj_phrase(concept, rng, allow_a=False):
    label = np_label(concept)
    if concept in MASS_NOUNS:
        return label
    if allow_a and concept in ARTICLE_NOUNS:
        return rng.choice((f"a {label}", f"the {label}"))
    return f"the {label}"


def cap(text):
    return text[0].upper() + text[1:] if text else text


def render_atom(expr, rng, modal=False, negated=False, should_style=False):
    head = expr[0]
    if head == "rises":
        _, a, b = expr
        prep = rng.choice(("over", "above"))
        if negated:
            v = "fail to rise" if should_style else "does not rise"
        elif modal:
            v = "must rise"
        else:
            v = "rise" if should_style else "rises"
        return f"the {np_label(a)} {v} {prep} the {np_label(b)}"

    if head == "listens":
        _, a, b = expr
        if negated:
            v = "fail to listen to" if should_style else "does not listen to"
        elif modal:
            v = "must listen to"
        else:
            v = "listen to" if should_style else "listens to"
        return f"the {np_label(a)} {v} the {np_label(b)}"

    if head == "watches":
        _, a, b = expr
        if negated:
            v = "fail to watch" if should_style else "does not watch"
        elif modal:
            v = "must watch"
        else:
            v = "watch" if should_style else "watches"
        return f"the {np_label(a)} {v} the {np_label(b)}"

    if head == "guards":
        _, a, b = expr
        if negated:
            v = "fail to guard" if should_style else "does not guard"
        elif modal:
            v = "must guard"
        else:
            v = "guard" if should_style else "guards"
        return f"the {np_label(a)} {v} the {np_label(b)}"

    if head == "opens":
        _, a, b = expr
        if negated:
            v = "fail to open" if should_style else "does not open"
        elif modal:
            v = "must open"
        else:
            v = "open" if should_style else "opens"
        return f"the {np_label(a)} {v} the {np_label(b)}"

    if head == "speaks":
        _, a, b = expr
        if negated:
            v = "fail to speak to" if should_style else "does not speak to"
        elif modal:
            v = "must speak to"
        else:
            v = "speak to" if should_style else "speaks to"
        return f"the {np_label(a)} {v} the {np_label(b)}"

    if head == "gives":
        _, a, b, c = expr
        item = b if b in MASS_NOUNS else f"the {np_label(b)}"
        if negated:
            v = "fail to give" if should_style else "does not give"
        elif modal:
            v = "must give"
        else:
            v = "give" if should_style else "gives"
        return f"the {np_label(a)} {v} {item} to the {np_label(c)}"

    if head == "carry":
        _, a, b = expr
        item = b if b in MASS_NOUNS else obj_phrase(b, rng, allow_a=True)
        if negated:
            if should_style:
                return f"the {np_label(a)} fail to carry {b if b in MASS_NOUNS else np_label(b)}"
            choice = rng.choice((
                f"the {np_label(a)} does not carry {item}",
                f"the {np_label(a)} carries no {np_label(b)}",
                f"the {np_label(a)} fails to carry {item}",
            ))
            return choice
        if modal:
            return f"the {np_label(a)} must carry {item}"
        return f"the {np_label(a)} {'carry' if should_style else 'carries'} {item}"

    if head == "powers":
        _, a, b = expr
        det = rng.choice(("the", "the", "its")) if a == "battery" else "the"
        if negated:
            if should_style:
                return f"{det} {np_label(a)} fail to power the {np_label(b)}"
            return rng.choice((
                f"{det} {np_label(a)} does not power the {np_label(b)}",
                f"{det} {np_label(a)} fails to power the {np_label(b)}",
            ))
        if modal:
            return f"{det} {np_label(a)} must power the {np_label(b)}"
        return f"{det} {np_label(a)} {'power' if should_style else 'powers'} the {np_label(b)}"

    if head == "send-word":
        _, a = expr
        if negated:
            return f"the {np_label(a)} does not send word"
        if modal:
            return f"the {np_label(a)} must send word"
        return f"the {np_label(a)} sends word"

    if head == "store":
        _, a, place, cnt = expr
        _, num, unit = cnt
        if modal:
            return rng.choice((
                f"the {np_label(a)} must record a count of {num} {unit} in the {np_label(place)}",
                f"the {np_label(a)} must enter a count of {num} {unit} at the {np_label(place)}",
                f"the {np_label(a)} must record {num} {unit} in the {np_label(place)}",
                f"the {np_label(a)} must store a count of {num} {unit} in the {np_label(place)}",
            ))
        return f"the {np_label(a)} records a count of {num} {unit} in the {np_label(place)}"

    raise ValueError(f"Unsupported atom: {expr}")


def render_clause(clause, rng, lower_start=False):
    head = clause[0]
    if head == "address":
        name = clause[1]
        return rng.choice((f"To {name}:", f"To {name}.", f"For {name}:"))

    if head == "metaphor":
        inner = clause[1]
        body = render_atom(inner, rng)
        style = rng.choice(("implicit", "implicit", "as-figure", "picture"))
        if style == "implicit":
            s = f"{cap(body)}."
        elif style == "as-figure":
            s = f"As a figure, {body}."
        else:
            s = f"Picture this: {body}."
        return s

    if head == "must":
        inner = clause[1]
        if inner[0] == "not" and inner[1][0] == "before":
            _, act, when = inner[1]
            if act[0] == "dispatch":
                obj = act[1]
                s = rng.choice((
                    f"do not dispatch the {np_label(obj)} before {np_label(when)}.",
                    f"never dispatch the {np_label(obj)} before {np_label(when)}.",
                    f"the {np_label(obj)} must not be dispatched before {np_label(when)}.",
                ))
            elif act[0] == "opens":
                _, a, b = act
                s = f"the {np_label(a)} must not open the {np_label(b)} before {np_label(when)}."
            else:
                raise ValueError(f"Unsupported before inner: {act}")
            return s if lower_start else cap(s)
        if inner[0] == "before":
            _, act, when = inner
            if act[0] == "dispatch":
                obj = act[1]
                s = f"the {np_label(obj)} must be dispatched before {np_label(when)}."
            elif act[0] == "opens":
                _, a, b = act
                s = f"the {np_label(a)} must open the {np_label(b)} before {np_label(when)}."
            else:
                raise ValueError(f"Unsupported positive before inner: {act}")
            return s if lower_start else cap(s)
        if inner[0] == "not":
            sub = inner[1]
            if sub[0] == "opens":
                _, a, b = sub
                s = f"the {np_label(a)} must not open the {np_label(b)}."
            elif sub[0] == "carry":
                _, a, b = sub
                s = f"the {np_label(a)} must not carry {b if b in MASS_NOUNS else 'the ' + np_label(b)}."
            else:
                raise ValueError(f"Unsupported must-not: {sub}")
            return s if lower_start else cap(s)
        s = render_atom(inner, rng, modal=True) + "."
        return s if lower_start else cap(s)

    if head == "if":
        _, cond, cons = clause
        use_should = rng.random() < 0.30
        if cond[0] == "not":
            cond_txt = render_atom(cond[1], rng, negated=True, should_style=use_should)
        else:
            cond_txt = render_atom(cond, rng, negated=False, should_style=use_should)
        if cons[0] == "must":
            cons_txt = render_clause(cons, rng, lower_start=True)
        else:
            cons_txt = render_atom(cons, rng) + "."
        prefix = "Should" if use_should else rng.choice(("If", "If", "When"))
        s = f"{prefix} {cond_txt}, {cons_txt}"
        return s[0].lower() + s[1:] if lower_start else s

    s = render_atom(clause, rng) + "."
    return s if lower_start else cap(s)


def render_document(genre, clauses, rng):
    if genre == "poem":
        return "\n".join(render_clause(c, rng) for c in clauses)
    parts = []
    for idx, c in enumerate(clauses):
        if idx == 1 and clauses[0][0] == "address" and parts[0].endswith(":") and rng.random() < 0.35:
            parts.append(render_clause(c, rng, lower_start=True))
        else:
            parts.append(render_clause(c, rng))
    return " ".join(parts)


def random_number(rng):
    bucket = rng.random()
    if bucket < 0.14:
        return "0"
    if bucket < 0.42:
        n = rng.randint(1, 19)
    elif bucket < 0.78:
        n = rng.randint(20, 99)
    else:
        n = rng.randint(100, 999)
    while str(n) in FORBIDDEN_LITERALS:
        n += 1
    return str(n)


def random_count(rng):
    num = random_number(rng)
    unit = rng.choice(TRAIN_UNITS)
    # Keep ("0", "sacks") strictly out of training so the granary fixture stays compositional
    if num == "0" and unit == "sacks":
        unit = rng.choice(TRAIN_UNITS[1:])
    return ("count", num, unit)


def make_condition(rng):
    kind = rng.choice(("carry_neg", "carry_pos", "powers_neg", "powers_pos", "rises_pos", "opens_neg", "guards_neg"))
    if kind == "carry_neg":
        return ("not", ("carry", "boat", rng.choice(GOODS)))
    if kind == "carry_pos":
        return ("carry", "boat", rng.choice(GOODS))
    if kind == "powers_neg":
        return ("not", ("powers", "battery", "emergency-light"))
    if kind == "powers_pos":
        return ("powers", "battery", "emergency-light")
    if kind == "rises_pos":
        return ("rises", rng.choice(("river", "sun", "moon")), rng.choice(("storehouse", "river", "gate", "pond")))
    if kind == "opens_neg":
        return ("not", ("opens", rng.choice(ACTORS), "gate"))
    return ("not", ("guards", rng.choice(ACTORS), rng.choice(("storehouse", "gate", "path"))))


def make_consequence(rng):
    kind = rng.choice(("store", "store", "send-word", "send-word", "opens", "guards", "gives", "prohibit_dispatch"))
    if kind == "store":
        return ("must", ("store", rng.choice(ACTORS), rng.choice(("storehouse", "gate")), random_count(rng)))
    if kind == "send-word":
        return ("must", ("send-word", rng.choice(ACTORS)))
    if kind == "opens":
        return ("must", ("opens", rng.choice(ACTORS), "gate"))
    if kind == "guards":
        return ("must", ("guards", rng.choice(ACTORS), rng.choice(("storehouse", "gate", "boat", "path"))))
    if kind == "gives":
        a = rng.choice(ACTORS)
        other = "keeper" if a == "scribe" else "scribe"
        return ("must", ("gives", a, rng.choice(GOODS), other))
    return ("must", ("not", ("before", ("dispatch", "boat"), rng.choice(TIMES))))


def make_action_clause(rng):
    kind = rng.choice((
        "must_carry", "prohibit_dispatch", "prohibit_open", "allow_open_before",
        "must_guard", "must_give", "must_open", "if_clause", "if_clause", "if_clause",
    ))
    if kind == "must_carry":
        return ("must", ("carry", "boat", rng.choice(GOODS)))
    if kind == "prohibit_dispatch":
        return ("must", ("not", ("before", ("dispatch", "boat"), rng.choice(TIMES))))
    if kind == "prohibit_open":
        return ("must", ("not", ("before", ("opens", rng.choice(ACTORS), "gate"), rng.choice(TIMES))))
    if kind == "allow_open_before":
        return ("must", ("before", ("opens", rng.choice(ACTORS), "gate"), rng.choice(TIMES)))
    if kind == "must_guard":
        return ("must", ("guards", rng.choice(ACTORS), rng.choice(("storehouse", "gate", "path", "boat"))))
    if kind == "must_give":
        a = rng.choice(ACTORS)
        other = "keeper" if a == "scribe" else "scribe"
        return ("must", ("gives", a, rng.choice(GOODS), other))
    if kind == "must_open":
        return ("must", ("opens", rng.choice(ACTORS), "gate"))
    return ("if", make_condition(rng), make_consequence(rng))


def make_poem_clause(rng, force_metaphor=False):
    if force_metaphor or rng.random() < 0.35:
        kind = rng.choice(("carry", "carry", "speaks", "opens", "guards"))
        if kind == "carry":
            carrier = rng.choice(POETIC_CARRIERS)
            theme = rng.choice([t for t in POETIC_THEMES if t != carrier])
            return ("metaphor", ("carry", carrier, theme))
        if kind == "speaks":
            speaker = rng.choice(("night", "wind", "river", "moon", "sky", "flame"))
            target = rng.choice(("heart", "scribe", "keeper", "pond", "path"))
            return ("metaphor", ("speaks", speaker, target))
        if kind == "opens":
            return ("metaphor", ("opens", rng.choice(("dawn", "sun", "moon", "wind")), rng.choice(("sky", "heart", "path", "gate"))))
        return ("metaphor", ("guards", rng.choice(("night", "star", "moon", "river")), rng.choice(("pond", "path", "storehouse", "heart"))))

    kind = rng.choice(("rises", "listens", "watches", "guards", "speaks"))
    if kind == "rises":
        a = rng.choice(CELESTIAL)
        b = rng.choice([p for p in PLACES if p != a])
        return ("rises", a, b)
    if kind == "listens":
        return ("listens", rng.choice(ACTORS), rng.choice(("wind", "river", "night", "pond")))
    if kind == "watches":
        return ("watches", rng.choice(ACTORS), rng.choice(("river", "pond", "path", "sky", "gate", "moon", "star", "flame")))
    if kind == "guards":
        return ("guards", rng.choice(ACTORS), rng.choice(("gate", "storehouse", "path", "flame")))
    return ("speaks", rng.choice(ACTORS), rng.choice(("heart", "wind", "moon", "sky")))


def tree_contains_forbidden(node):
    if isinstance(node, str):
        return node in FORBIDDEN_LITERALS
    return any(tree_contains_forbidden(child) for child in node)


def synthetic_cases(seed=20261204):
    rng = random.Random(seed)
    heldout_packets = {encode_document(row["genre"], row["clauses"]) for row in HELD_OUT}
    heldout_trees = {(row["genre"], row["clauses"]) for row in HELD_OUT}

    cases = []
    seen_pairs = set()

    def try_add(genre, tree):
        if tree_contains_forbidden(tree):
            return False
        packet = encode_document(genre, tree)
        if packet in heldout_packets or (genre, tree) in heldout_trees:
            return False
        prose = render_document(genre, tree, rng)
        for bad in FORBIDDEN_LITERALS:
            if bad in prose:
                return False
        key = (genre, prose, tree)
        if key in seen_pairs:
            return False
        if decode_document(packet) != (genre, tree):
            raise ValueError(f"Round-trip failed on {genre} {tree}")
        seen_pairs.add(key)
        cases.append((genre, prose, tree))
        return True

    # 1. Poems: 1, 2, 3, and 4 lines (with explicit and implicit metaphor)
    while sum(1 for g, _, _ in cases if g == "poem") < 520:
        n_lines = rng.choice((1, 2, 2, 3, 3, 3, 4))
        clauses = []
        for idx in range(n_lines):
            force_m = (idx == n_lines - 1 and n_lines >= 2 and rng.random() < 0.70)
            c = make_poem_clause(rng, force_metaphor=force_m)
            if c not in clauses:
                clauses.append(c)
        if clauses:
            try_add("poem", tuple(clauses))

    # 2. Ledgers: 1 to 2 clauses, covering counts (incl. 0, 1..999, 280+ open units), battery/light, prohibitions, actions
    while sum(1 for g, _, _ in cases if g == "ledger") < 720:
        n_clauses = rng.choice((1, 1, 1, 1, 2))
        clauses = []
        for _ in range(n_clauses):
            c = make_action_clause(rng)
            if c not in clauses:
                clauses.append(c)
        if clauses:
            try_add("ledger", tuple(clauses))

    # 3. Letters: address(name) + 1, 2, or 3 clauses (total 2..4 clauses) in varied orders
    while sum(1 for g, _, _ in cases if g == "letter") < 720:
        name = rng.choice(TRAIN_NAMES)
        n_body = rng.choice((1, 2, 2, 3, 3))
        clauses = [("address", name)]
        for _ in range(n_body):
            c = make_action_clause(rng)
            if c not in clauses:
                clauses.append(c)
        if len(clauses) >= 2:
            try_add("letter", tuple(clauses))

    return cases


def json_line(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    cases = synthetic_cases()
    heldout_packets = {encode_document(row["genre"], row["clauses"]) for row in HELD_OUT}

    # Verify all held-out cases round-trip cleanly
    for row in HELD_OUT:
        pkt = encode_document(row["genre"], row["clauses"])
        if decode_document(pkt) != (row["genre"], row["clauses"]):
            raise ValueError(f"Held-out case failed round-trip: {row['title']}")

    rows = []
    for index, (genre, prose, tree) in enumerate(cases):
        packet = encode_document(genre, tree)
        if packet in heldout_packets:
            raise ValueError("Held-out packet leaked into training")
        role_targets = [
            ("encode", encoded_input(genre, prose), packet),
            ("read", packet, json_line({"genre": genre, "clauses": tree, "english": prose})),
            # CRITICAL FIX vs v0.1: train reply on ALL documents (1-clause and multi-clause across all 3 genres!)
            ("reply", packet, encode_document(genre, tree[-1:])),
        ]
        for role, payload, target in role_targets:
            row = messages(role, payload)
            row.append({"role": "assistant", "thinking": FORMS[genre][0], "content": target})
            rows.append(json_line({"messages": row, "effort": "low"}))

        if index % 9 == 0:
            q, a = ENGLISH_RETENTION[index % len(ENGLISH_RETENTION)]
            row = [
                {"role": "user", "content": q},
                {"role": "assistant", "thinking": "Answer clearly and concisely.", "content": a},
            ]
            rows.append(json_line({"messages": row, "effort": "low"}))
        elif index % 11 == 0:
            row = [
                {"role": "user", "content": f"Repeat the text exactly:\n{prose}"},
                {"role": "assistant", "thinking": "Copy the given text.", "content": prose},
            ]
            rows.append(json_line({"messages": row, "effort": "low"}))

    rows = list(dict.fromkeys(rows))
    random.Random(42).shuffle(rows)
    (out / "train.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (out / "heldout.json").write_text(json_line(HELD_OUT) + "\n", encoding="utf-8")
    print(f"{len(rows)} unique training rows from {len(cases)} cases; {len(HELD_OUT)} disjoint held-out packets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    prepare(parser.parse_args().out)
