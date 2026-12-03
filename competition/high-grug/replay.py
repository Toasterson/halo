"""Replay supplied-protocol senders without a model receiver; count optional wire tokens."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from make_data import heldout_handoffs


IDENTIFIER = r"[A-Za-z0-9][A-Za-z0-9_-]*"
TIME = r"(?:[01][0-9]|2[0-3]):[0-5][0-9]"
PACKET = re.compile(
    rf"ACTION (?P<action>MOVE|HOLD|RETURN) \| ITEM (?P<item>{IDENTIFIER})"
    rf" \| PLACE (?P<place>{IDENTIFIER}) \| SLOT (?P<slot>{TIME})"
)
SUPPLIED = ("supplied-base", "supplied-adapter")


def decode_packet(message):
    """Return a four-field packet or None; do not repair malformed packets."""
    match = PACKET.fullmatch(message.strip())
    return match.groupdict() if match else None


def replay(artifacts, expected):
    counts = Counter()
    seen = set()
    for path in artifacts:
        for record in json.loads(path.read_text(encoding="utf-8"))["handoffs"]:
            condition = record["condition"]
            if condition not in SUPPLIED:
                continue
            facts = record["facts"]
            key = (record["seed"], condition, facts)
            if key in seen:
                raise ValueError(f"Duplicate handoff: {key[:2]}")
            seen.add(key)
            if record["expected"] != expected[facts]["fields"]:
                raise ValueError(f"Run expectation does not match the generated case: {facts}")
            counts[condition, "attempted"] += 1
            if record["sent"]["complete"]:
                fields = decode_packet(record["sent"]["text"])
                counts[condition, "decoded_exact"] += fields == expected[facts]["fields"]
            counts[condition, "model_receiver_exact"] += bool(record["correct"])

    seeds = {seed for seed, _, _ in seen}
    if not seeds or seen != {(seed, condition, facts) for seed in seeds for condition in SUPPLIED for facts in expected}:
        raise ValueError("Missing supplied-protocol handoffs for at least one seed")
    return {
        "seeds": sorted(seeds),
        "results": {
            condition: {
                key: counts[condition, key]
                for key in ("attempted", "decoded_exact", "model_receiver_exact")
            }
            for condition in SUPPLIED
        },
    }


def wire_tokens(tokenizer_path, examples):
    from tokenizers import Tokenizer  # noqa: PLC0415 — optional for decoder-only replay.

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    totals = Counter()
    for case in examples:
        fields = case["fields"]
        english = f"{fields['action'].title()} {fields['item']} for {fields['place']} at {fields['slot']}."
        compact_json = json.dumps(fields, separators=(",", ":"))
        positional = "|".join(fields[key] for key in ("action", "item", "place", "slot"))
        for label, message in (
            ("plain_english", english), ("compact_json", compact_json),
            ("labeled_high_grug", case["packet"]), ("positional_candidate", positional),
        ):
            totals[label] += len(tokenizer.encode(message, add_special_tokens=False).ids)
    return dict(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path, nargs="+")
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    examples = list(heldout_handoffs())
    result = replay(args.artifacts, {case["facts"]: case for case in examples})
    if args.tokenizer:
        result["wire_tokens_on_unique_cases"] = wire_tokens(args.tokenizer, examples)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
