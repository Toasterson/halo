"""Website handoff vocabulary, synthetic examples, and static acceptance checks."""

import argparse
import html
import itertools
import json
import random
from html.parser import HTMLParser
from pathlib import Path

SIGNS = {
    "brief": "𓏛", "website": "𓍷", "code": "𓂧", "send": "𓂻",
    "review": "𓁹", "accept": "𓄣", "revise": "𓅓", "end": "𓏏",
    "title": "𓇋", "viewport": "𓇳", "language": "𓂋", "main": "𓉐",
    "nav": "𓈖", "faq": "𓆑", "hours": "𓇼", "contact": "𓃀",
}
FEATURES = {
    "nav": "navigation linking to the existing #visit section",
    "faq": "a details/summary FAQ titled What should I bring?",
    "hours": "an opening-hours table with a caption and row-header cells",
    "contact": "a contact link to mailto:hello@example.org",
}
REQUIREMENTS = ("title", "viewport", "language", "main")
INSTRUCTIONS = (
    "High Grug, website profile. Sign to meaning: "
    + ", ".join(f"{glyph}={name}" for name, glyph in SIGNS.items())
    + ". A brief has a sign line then the exact title on its own line. "
    "The first line is brief website, requested feature signs, end. "
    "Always use English document language, a responsive viewport, a matching title and main heading. "
    + "; ".join(f"{name}: {meaning}" for name, meaning in FEATURES.items())
    + ". A coder returns code send end, newline, then the complete HTML document. "
    "A reviewer returns accept end if all requested checks pass, otherwise revise, "
    "missing checks in this order: title viewport language main nav faq hours contact, then end. "
    "Use glyphs for the protocol. Keep the title and HTML as literal text. "
    "Use a short glyph checklist for intermediate work when useful."
)
ENGLISH = (
    "You are collaborating on a standalone English HTML website. "
    "A valid document needs an exact title and main heading, an English language attribute and a responsive viewport. "
    + "; ".join(f"{name}: {meaning}" for name, meaning in FEATURES.items())
    + ". The PM replies with BRIEF followed by space-separated requested feature names, then the exact title on a new line. "
    "The coder replies with CODE REVIEW on its own line, then the complete HTML. "
    "The reviewer replies ACCEPT, or REVISE followed by failed checks in this order: "
    "title viewport language main nav faq hours contact."
)
DEMO = ("Night Market Field Guide", ("nav", "faq", "contact"))
HELD_OUT = (
    DEMO,
    ("River Cleanup Check-in", ("nav", "hours", "contact")),
    ("Repair Café Open Day", ("faq", "hours", "contact")),
    ("Open Observatory Evening", ("nav", "faq", "hours")),
)
TRAIN_TOPICS = tuple(itertools.product(
    ("Birch", "Cedar", "Elm", "Hazel", "Linden", "Maple", "Oak", "Willow"),
    ("Art Exchange", "Book Stall", "Choir Night", "Craft Hall", "Garden Tour", "Music Circle", "Photo Club", "Reading Room"),
))


def signs(*labels):
    return "".join(SIGNS[label] for label in labels)


def brief(title, features, glyph=True):
    header = signs("brief", "website", *features, "end") if glyph else " ".join(("BRIEF", *features))
    return f"{header}\n{title}"


def coder_packet(source, glyph=True):
    header = signs("code", "send", "end") if glyph else "CODE REVIEW"
    return f"{header}\n{source}"


def review_packet(failures, glyph=True):
    if glyph:
        return signs("revise", *failures, "end") if failures else signs("accept", "end")
    return " ".join(("REVISE", *failures)) if failures else "ACCEPT"


def user_brief(title, features):
    return f"Plan a standalone website titled {title!r}. Include " + "; ".join(FEATURES[name] for name in features) + "."


def prompt(role, payload, glyph=True):
    return [
        {"role": "system", "content": f"{INSTRUCTIONS if glyph else ENGLISH}\nYour role is {role}."},
        {"role": "user", "content": payload},
    ]


class Website(HTMLParser):
    """Collect actual HTML elements and text without executing a candidate."""

    def __init__(self):
        super().__init__()
        self.tags = []
        self.stack = []
        self.text = {"title": "", "h1": "", "summary": ""}

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs), tuple(self.stack)))
        if tag not in {"area", "base", "br", "col", "embed", "hr", "img", "input", "link",
                       "meta", "param", "source", "track", "wbr"}:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in self.stack:
            index = len(self.stack) - 1 - self.stack[::-1].index(tag)
            del self.stack[index:]

    def handle_data(self, data):
        for tag in self.text:
            if tag in self.stack and (tag != "h1" or "main" in self.stack):
                self.text[tag] += data

    def find(self, name, *, within=None, **attrs):
        return any(tag == name and (within is None or within in stack)
                   and all(a.get(key) == value for key, value in attrs.items())
                   for tag, a, stack in self.tags)


def failed_checks(source, title, features):
    site = Website()
    site.feed(source)
    site.close()
    checks = {
        "title": site.text["title"].strip() == title,
        "viewport": any(tag == "meta" and attrs.get("name") == "viewport"
                        and "width=device-width" in (attrs.get("content") or "").replace(" ", "")
                        for tag, attrs, _ in site.tags),
        "language": site.find("html", lang="en"),
        "main": site.text["h1"].strip() == title,
        "nav": site.find("a", within="nav", href="#visit") and site.find("section", id="visit"),
        "faq": site.find("summary", within="details") and site.text["summary"].strip() == "What should I bring?",
        "hours": site.find("caption", within="table") and site.find("th", within="table", scope="row"),
        "contact": site.find("a", href="mailto:hello@example.org"),
    }
    return [name for name in (*REQUIREMENTS, *features) if not checks[name]]


def example_html(title, features, variant):
    page = html.escape(title)
    parts = {
        "nav": '<nav><a href="#visit">Plan your visit</a></nav>',
        "faq": "<details><summary>What should I bring?</summary><p>A reusable bottle.</p></details>",
        "hours": '<table><caption>Opening hours</caption><tr><th scope="row">Saturday</th><td>10–16</td></tr></table>',
        "contact": '<footer><a href="mailto:hello@example.org">Email the organisers</a></footer>',
    }
    nav = parts["nav"] if "nav" in features else ""
    content = "\n".join(parts[name] for name in features if name != "nav")
    intro = ("Everyone is welcome.", "Drop in during opening hours.", "Bring a friend.")[variant % 3]
    color = ("#23405b", "#3f3059", "#224d43")[variant % 3]
    return f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{page}</title>
<style>body{{font:1rem/1.55 system-ui;margin:auto;max-width:45rem;padding:1.5rem;color:{color}}}
a{{color:inherit}}td,th{{padding:.3rem .6rem;text-align:left}}</style></head>
<body>{nav}
<main><h1>{page}</h1><section id="visit"><h2>Visit</h2><p>{intro}</p>
{content}
</section></main></body></html>"""


def train_rows():
    rng = random.Random(42)
    bundles = [combo for n in (1, 2) for combo in itertools.combinations(FEATURES, n)]
    rows = []
    for index, topic in enumerate(TRAIN_TOPICS):
        title = " ".join(topic)
        for features in bundles:
            plan = brief(title, features)
            source = example_html(title, features, index)
            cases = [
                ("PM", user_brief(title, features), signs("website", *features), plan),
                ("coder", plan, signs("title", "viewport", "language", "main", *features), coder_packet(source)),
                ("reviewer", f"{plan}\n\n{coder_packet(source)}", signs("review", *features), review_packet([])),
            ]
            missing = features[index % len(features)]
            altered = example_html(title, [name for name in features if name != missing], index)
            findings = failed_checks(altered, title, features)
            if findings != [missing] or failed_checks(source, title, features):
                raise ValueError(f"Invalid training fixture for {title}: {findings}")
            cases.append(("reviewer", f"{plan}\n\n{coder_packet(altered)}",
                          signs("review", *findings), review_packet(findings)))
            for role, payload, checklist, answer in cases:
                messages = prompt(role, payload)
                messages.append({"role": "assistant", "thinking": checklist, "content": answer})
                rows.append({"messages": messages, "effort": "low"})
            messages = [
                {"role": "system", "content": "Write a standalone HTML document. Return only HTML."},
                {"role": "user", "content": user_brief(title, features)},
                {"role": "assistant", "thinking": "Check the required content and document structure.", "content": source},
            ]
            rows.append({"messages": messages, "effort": "low"})
    rng.shuffle(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "train.jsonl").open("w") as stream:
        for row in train_rows():
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.out / "held-out.json").write_text(json.dumps(HELD_OUT, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
