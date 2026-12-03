"""Generate position-coded decision and review traces for toy dispatch cases."""

import argparse
import json
from itertools import product
from pathlib import Path


TRAIN = (("library", "cart"), ("theatre", "prop"), ("pantry", "crate"), ("fair", "box"))
HELD_OUT = (("kiln", "rack"), ("archive", "folio"), ("studio", "lamp"), ("lab", "tray"))
STATES = ("GRANTED", "PENDING", "DENIED")
CONSTRAINTS = ("MATCH", "WRONG_ITEM", "CLOSED")
POLICY = (
    "Apply rules in order: DENIED gives RETURN; PENDING gives HOLD; "
    "GRANTED with a wrong item or closed destination gives HOLD; otherwise MOVE."
)
AUTHOR = (
    f"You are the dispatch author. {POLICY} Respond only in three positional High Grug lines: "
    "OBS|item|destination|slot|clearance|constraint then "
    "RULE|DENIED/PENDING/WRONG_ITEM/CLOSED/CLEAR then DO|MOVE/HOLD/RETURN|item."
)
REVIEWER = (
    f"You are the dispatch reviewer. {POLICY} A candidate has positional lines OBS|item|destination|slot|clearance|constraint, "
    "RULE|reason, DO|action|item. Compare it with the facts and rule. "
    "Respond only in two lines: CHECK|OBS|RULE|DO when all match, otherwise CHECK|first wrong line's tag; "
    "then VERDICT|ACCEPT/REJECT|correct action."
)


def cases(families, serials):
    for (place, item_kind), serial, clearance, constraint in product(families, serials, STATES, CONSTRAINTS):
        item = f"{item_kind}-{serial}"
        destination = f"{place}-{serial + 1}"
        slot = f"{8 + serial % 9:02}:{(serial * 7) % 60:02}"
        reason = clearance if clearance != "GRANTED" else ("CLEAR" if constraint == "MATCH" else constraint)
        action = "RETURN" if reason == "DENIED" else "MOVE" if reason == "CLEAR" else "HOLD"
        facts = (
            f"Item {item}. Destination {destination}. Time {slot}. "
            f"Clearance {clearance}. Constraint {constraint}."
        )
        trace = [
            f"OBS|{item}|{destination}|{slot}|{clearance}|{constraint}",
            f"RULE|{reason}",
            f"DO|{action}|{item}",
        ]
        for error in ("none", ("OBS", "RULE", "DO")[(serial + STATES.index(clearance) + CONSTRAINTS.index(constraint)) % 3]):
            candidate = trace.copy()
            if error == "OBS":
                candidate[0] = candidate[0].replace(destination, destination + "-other")
            elif error == "RULE":
                candidate[1] = "RULE|DENIED" if reason != "DENIED" else "RULE|CLEAR"
            elif error == "DO":
                candidate[2] = f"DO|{'HOLD' if action == 'MOVE' else 'MOVE'}|{item}"
            review = (
                f"CHECK|OBS|RULE|DO\nVERDICT|ACCEPT|{action}" if error == "none"
                else f"CHECK|{error}\nVERDICT|REJECT|{action}"
            )
            yield {
                "family": place, "facts": facts, "error": error,
                "author": "\n".join(trace), "candidate": "\n".join(candidate), "reviewer": review,
            }


def write(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def sft(system, prompt, answer):
    return {"messages": [
        {"role": "system", "content": system}, {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
    ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    train = list(cases(TRAIN, range(10, 22)))
    training_rows = []
    for row in train:
        if row["error"] == "none":
            training_rows.append(sft(AUTHOR, row["facts"], row["author"]))
        training_rows.append(sft(REVIEWER, row["facts"] + "\nCandidate:\n" + row["candidate"], row["reviewer"]))
    write(output / "train.jsonl", training_rows)
    write(output / "heldout.jsonl", cases(HELD_OUT, range(70, 78)))


if __name__ == "__main__":
    main()
