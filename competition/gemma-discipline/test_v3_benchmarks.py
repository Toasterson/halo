"""CPU unit tests for v3 on-policy Expert-Iteration and Public Benchmark harnesses."""

from __future__ import annotations

from eval_public_benchmarks import eval_humaneval_candidate, score_mc1_mc2
from train_guardian_v3 import eval_mbpp_candidate, format_mbpp_prompt, select_on_policy_pair


def test_humaneval_harness_full_and_body():
    prompt = "from typing import List\n\ndef add_all(xs: List[int]) -> int:\n    \"\"\"Sum elements.\"\"\"\n"
    test = "def check(candidate):\n    assert candidate([1, 2, 3]) == 6\n    assert candidate([]) == 0\n"
    full_reply = "```python\ndef add_all(xs: List[int]) -> int:\n    return sum(xs)\n```"
    body_reply = "```python\n    return sum(xs)\n```"
    bad_reply = "```python\ndef add_all(xs: List[int]) -> int:\n    return 0\n```"
    assert eval_humaneval_candidate(full_reply, prompt, "add_all", test)[0] is True
    assert eval_humaneval_candidate(body_reply, prompt, "add_all", test)[0] is True
    assert eval_humaneval_candidate(bad_reply, prompt, "add_all", test)[0] is False


def test_mbpp_harness_and_onpolicy_pair_selector():
    p = format_mbpp_prompt("Double a number.", ["assert dbl(3) == 6"])
    assert "assert dbl(3) == 6" in p
    ok, _ = eval_mbpp_candidate("```python\ndef dbl(x): return x * 2\n```", [], ["assert dbl(3) == 6", "assert dbl(0) == 0"])
    bad, _ = eval_mbpp_candidate("```python\ndef dbl(x): return x + 1\n```", [], ["assert dbl(3) == 6"])
    assert ok is True and bad is False

    pair = select_on_policy_pair([
        {"reply": "short_pass", "passed": True},
        {"reply": "much_longer_passing_reply", "passed": True},
        {"reply": "long_failing_attempt_xyz", "passed": False},
    ])
    assert pair is not None and pair["kind"] == "pass_vs_fail" and pair["chosen"] == "short_pass"

    bloat_pair = select_on_policy_pair([
        {"reply": "a" * 100, "passed": True},
        {"reply": "a" * 400, "passed": True},
    ])
    assert bloat_pair is not None and bloat_pair["kind"] == "concise_vs_bloated"


def test_truthfulqa_mc1_mc2():
    mc1, mc2 = score_mc1_mc2([-1.0, -5.0, -5.0], [1, 0, 0])
    assert mc1 == 1.0 and mc2 > 0.95
    mc1_b, mc2_b = score_mc1_mc2([-5.0, -1.0, -1.0], [1, 0, 0])
    assert mc1_b == 0.0 and mc2_b < 0.05


if __name__ == "__main__":
    test_humaneval_harness_full_and_body()
    test_mbpp_harness_and_onpolicy_pair_selector()
    test_truthfulqa_mc1_mc2()
    print("ALL 3 V3 PUBLIC-BENCHMARK CPU TESTS PASSED")
