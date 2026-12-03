"""Produce synthetic High Grug handoffs with held-out scenario families."""

import argparse
import json
from itertools import product
from pathlib import Path


PROTOCOL = (
    "High Grug handoff format: "
    "ACTION <action> | ITEM <id> | PLACE <id> | SLOT <time>. "
    "Use the item, destination and time exactly as stated. "
    "Choose MOVE when clearance is granted, HOLD when it is pending, "
    "and RETURN when it is denied. Write one handoff line."
)

TRAIN_FAMILIES = (
    ("book fair", "moving book carts", "cart", "table"),
    ("community theatre", "moving prop cases", "case", "stage"),
    ("food pantry", "moving supply crates", "crate", "shelf"),
    ("swap meet", "moving display boxes", "box", "booth"),
)

EVAL_FAMILIES = (
    ("museum workshop", "moving model trays", "tray", "studio"),
    ("repair café", "moving tool bins", "bin", "bench"),
)

CLEARANCES = (
    ("granted", "MOVE"),
    ("pending", "HOLD"),
    ("denied", "RETURN"),
)


def handoffs(families, serials, slots):
    for (event, work, item_prefix, place_prefix), serial, slot, clearance in product(
        families, serials, slots, CLEARANCES
    ):
        state, action = clearance
        item = f"{item_prefix}-{serial}"
        place = f"{place_prefix}-{serial + 1}"
        facts = (
            f"You are helping with {work} at a {event}. "
            f"The item is {item}, the assigned destination is {place}, "
            f"and the handoff slot is {slot}. Clearance is {state}. "
            "Send the next volunteer a handoff."
        )
        fields = {"action": action, "item": item, "place": place, "slot": slot}
        packet = " | ".join(f"{name.upper()} {value}" for name, value in fields.items())
        yield {"family": event, "facts": facts, "fields": fields, "packet": packet}


def training_row(handoff):
    return {
        "messages": [
            {"role": "system", "content": PROTOCOL},
            {"role": "user", "content": handoff["facts"]},
            {"role": "assistant", "content": handoff["packet"]},
        ]
    }


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row) + "\n")


def heldout_handoffs():
    return handoffs(EVAL_FAMILIES, (57, 64, 79), ("10:05", "15:35"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train = handoffs(TRAIN_FAMILIES, (12, 25, 38, 41), ("09:15", "13:40"))
    write_jsonl(args.output_dir / "train.jsonl", map(training_row, train))
    write_jsonl(args.output_dir / "heldout.jsonl", heldout_handoffs())


if __name__ == "__main__":
    main()
