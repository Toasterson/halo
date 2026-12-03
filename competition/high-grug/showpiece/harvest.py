"""Run a toy repair, harvest public decision events, and render a static report."""

import argparse
import ast
import base64
import difflib
import hashlib
import html
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from make_data import heldout_handoffs  # noqa: E402
from replay import replay, wire_tokens  # noqa: E402


BUGGY = """\
def ready(action, item, requested_item):
    return action != "RETURN" and item == requested_item
"""
PATCHED = BUGGY.replace('action != "RETURN"', 'action == "MOVE"')

TESTS = """\
import unittest
from dispatch import ready


class DispatchTests(unittest.TestCase):
    def test_move_matching_item(self):
        self.assertTrue(ready("MOVE", "tray-57", "tray-57"))

    def test_hold_never_dispatches(self):
        self.assertFalse(ready("HOLD", "tray-57", "tray-57"))

    def test_return_never_dispatches(self):
        self.assertFalse(ready("RETURN", "tray-57", "tray-57"))

    def test_wrong_item_never_dispatches(self):
        self.assertFalse(ready("MOVE", "tray-57", "tray-58"))

    def test_unknown_action_never_dispatches(self):
        self.assertFalse(ready("UNKNOWN", "tray-57", "tray-57"))
"""

GLYPHS = {
    "observe": ("𓂀", "Observe the failure"),
    "infer": ("𓈖", "Draw a bounded conclusion"),
    "rule": ("𓇋", "State the required rule"),
    "edit": ("𓂝", "Apply a scoped edit"),
    "check": ("𓉐", "Check an invariant"),
    "review": ("𓅓", "Review the change"),
    "run": ("𓏏", "Run the tests"),
    "done": ("𓊹", "Accept with evidence"),
}

TOKENIZER_REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
TOKENIZER_SHA256 = "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3"


def run_tests(directory):
    result = subprocess.run(
        [sys.executable, "-m", "unittest", "-v", "test_dispatch.py"],
        cwd=directory, capture_output=True, text=True, check=False, timeout=10,
    )
    return result.returncode, result.stdout + result.stderr


def review(source, replacement):
    before, after = (ast.parse(text).body[0] for text in (source, replacement))
    assert isinstance(before, ast.FunctionDef) and isinstance(after, ast.FunctionDef)
    assert before.name == after.name == "ready" and ast.dump(before.args) == ast.dump(after.args)
    test = after.body[0]
    assert isinstance(test, ast.Return) and (
        ast.dump(test.value) == ast.dump(ast.parse(
            'action == "MOVE" and item == requested_item', mode="eval",
        ).body)
    )
    return "Signature unchanged. MOVE is required, and the item equality guard is still present."


def harvest():
    with TemporaryDirectory(prefix="high-grug-toy-") as tmp:
        root = Path(tmp)
        module = root / "dispatch.py"
        module.write_text(BUGGY, encoding="utf-8")
        (root / "test_dispatch.py").write_text(TESTS, encoding="utf-8")
        broken_rc, failed = run_tests(root)
        assert broken_rc == 1 and "FAILED (failures=2)" in failed
        assert "FAIL: test_hold_never_dispatches" in failed and "FAIL: test_unknown_action_never_dispatches" in failed
        module.write_text(PATCHED, encoding="utf-8")
        diff = "".join(difflib.unified_diff(
            BUGGY.splitlines(keepends=True), PATCHED.splitlines(keepends=True),
            "a/dispatch.py", "b/dispatch.py",
        ))
        reviewed = review(BUGGY, module.read_text(encoding="utf-8"))
        fixed_rc, passed = run_tests(root)
        assert fixed_rc == 0 and "Ran 5 tests" in passed

    return [
        {
            "role": "Tester", "title": "Reproduce the bug",
            "tokens": [("observe", "OBS|HOLD,UNKNOWN|FAIL", "HOLD and unknown actions incorrectly dispatched."),
                       ("run", "RUN|TEST|1", "The original test process exited with code 1.")],
            "message": ("REPORT|FAIL|2", "Two tests fail in the original code."),
            "evidence": failed,
        },
        {
            "role": "Engineer", "title": "Diagnose the guard",
            "tokens": [("infer", "INFER|GUARD|NOT_RETURN", "The negative guard lets through every action except RETURN."),
                       ("rule", "RULE|ALLOW_MOVE_ONLY", "Only explicit MOVE permission can dispatch."),
                       ("check", "CHECK|ITEM_MATCH", "The item must still match the request.")],
            "message": ("PROPOSE|GUARD|MOVE_ONLY", "Change the guard to allow MOVE only."),
            "evidence": BUGGY,
        },
        {
            "role": "Engineer", "title": "Make the smallest repair",
            "tokens": [("edit", "EDIT|GUARD|EQ_MOVE", "Replace the permissive guard with an explicit MOVE check.")],
            "message": ("PATCH|DISPATCH|1_LINE", "Applied a one-line patch to the dispatch guard."),
            "evidence": diff,
        },
        {
            "role": "Automated reviewer", "title": "Check what the patch preserved",
            "tokens": [("review", "REVIEW|AST|SIGNATURE_SAME", "The function name and parameter list are unchanged."),
                       ("check", "CHECK|MOVE,ITEM_MATCH", "The revised expression requires MOVE and item equality.")],
            "message": ("VERDICT|ACCEPT|GUARD", "The automated review accepted the guard change."),
            "evidence": reviewed,
        },
        {
            "role": "Tester", "title": "Verify the repair",
            "tokens": [("run", "RUN|TEST|0", "The repaired test process exited with code 0."),
                       ("done", "DONE|TEST|5/5", "All five tests passed: four regression/guard cases plus the allowed MOVE.")],
            "message": ("REPORT|PASS|5", "All five tests passed after the patch."),
            "evidence": passed,
        },
    ]


def transcript_html(events):
    cards = []
    for index, event in enumerate(events, 1):
        parts = []
        glosses = []
        for position, (name, compact, gloss) in enumerate(event["tokens"], 1):
            glyph, translation = GLYPHS[name]
            key = f"gloss-{index}-{position}"
            parts.append(f"""
              <span class="word">
                <button class="symbol" type="button" aria-label="{html.escape(translation, quote=True)}"
                    aria-describedby="{key}" aria-expanded="false">
                  <span class="glyph" aria-hidden="true">{glyph}</span>
                  <code class="compact">{html.escape(compact)}</code>
                </button>
                <span id="{key}" class="gloss" role="tooltip">{html.escape(gloss)}</span>
              </span>""")
            glosses.append(f"<li>{html.escape(gloss)}</li>")
        message, message_gloss = event["message"]
        role = event["role"]
        cards.append(f"""
          <article class="stage" data-speaker="{html.escape(role, quote=True)}">
            <span class="stage-index">{index:02}</span>
            <div class="turn"><span class="role">{html.escape(role)}</span>
              <div class="reasoning-card">
                <span class="card-label">Reasoning</span>
                <div class="words">{''.join(parts)}</div>
                <ul class="translation">{''.join(glosses)}</ul>
              </div>
              <div class="message-card">
                <h3>{html.escape(event['title'])}</h3>
                <code>{html.escape(message)}</code>
                <p class="translation">{html.escape(message_gloss)}</p>
                <details><summary>Inspect harvested evidence</summary><pre>{html.escape(event['evidence'])}</pre></details>
              </div>
            </div>
          </article>""")
    return "".join(cards)


def render(args):
    tokenizer_sha = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    if tokenizer_sha != TOKENIZER_SHA256:
        raise ValueError(f"Unexpected tokenizer SHA-256: {tokenizer_sha}")
    examples = list(heldout_handoffs())
    wire = wire_tokens(args.tokenizer, examples)
    result = replay(args.artifacts, {case["facts"]: case for case in examples})
    assert result["seeds"] == [42, 43, 44]
    assert all(arm["attempted"] == len(examples) * 3 for arm in result["results"].values())
    events = harvest()
    labels = {
        "plain_english": "Concise English",
        "compact_json": "Compact JSON",
        "labeled_high_grug": "Labeled High Grug",
        "positional_candidate": "Positional High Grug",
    }
    bars = "".join(
        f'<div class="bar-row"><span>{labels[key]}</span>'
        f'<div class="track"><span style="width:{100 * count / max(wire.values()):.2f}%"></span></div>'
        f'<strong>{count:,}</strong></div>'
        for key, count in wire.items()
    )
    replay_rows = "".join(
        f'<tr><th scope="row">{label}</th><td>{row["model_receiver_exact"]}/{row["attempted"]}</td>'
        f'<td>{row["decoded_exact"]}/{row["attempted"]}</td></tr>'
        for label, row in zip(("Prompted sender", "Trained sender"), result["results"].values(), strict=True)
    )
    font = args.font.read_bytes()
    if not font.startswith(b"wOF2"):
        raise ValueError("Expected an Egyptian Hieroglyphs WOFF2 subset")
    license_text = args.font.with_name("OFL.txt").read_text(encoding="utf-8")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    compact = "\n".join(token[1] for event in events for token in event["tokens"])
    gloss = "\n".join(" ".join(token[2] for token in event["tokens"]) for event in events)
    compact_tokens, gloss_tokens = [
        len(tokenizer.encode(text, add_special_tokens=False).ids) for text in (compact, gloss)
    ]
    values = {
        "FONT": base64.b64encode(font).decode(),
        "FONT_LICENSE": html.escape(license_text),
        "TRANSCRIPT": transcript_html(events),
        "BARS": bars,
        "REPLAY": replay_rows,
        "SAVING": f'{1 - wire["positional_candidate"] / wire["plain_english"]:.1%}',
        "REVISION": TOKENIZER_REVISION,
        "COMPACT_TOKENS": str(compact_tokens),
        "GLOSS_TOKENS": str(gloss_tokens),
    }
    page = (HERE / "report.html").read_text(encoding="utf-8")
    for name, value in values.items():
        page = page.replace("{{" + name + "}}", value)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "index.html").write_text(page, encoding="utf-8")
    (args.output / "README.md").write_text(
        (HERE / "space-readme.md").read_text(encoding="utf-8"), encoding="utf-8",
    )
    with (args.output / "transcript.jsonl").open("w", encoding="utf-8") as output:
        for index, event in enumerate(events, 1):
            output.write(json.dumps({"step": index, **event}, ensure_ascii=False) + "\n")
    print(json.dumps({
        "wire_tokens": wire, "replay": result, "events": len(events),
        "toy_transcript_tokens": {"compact": compact_tokens, "english_gloss": gloss_tokens},
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path, nargs="+")
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--font", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    render(parser.parse_args())
