"""Compute Rényi efficiency (alpha=2.5, Zouhar et al. ACL 2023) and token density for v0.3 vs. v0.4."""

import json
import math
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer

import corpus_v4
import prototype_v4


def renyi_efficiency(counts: Counter, alpha: float = 2.5):
    total = sum(counts.values())
    vocab_used = len(counts)
    if total == 0 or vocab_used <= 1:
        return 0.0, 0.0
    probs = [c / total for c in counts.values()]
    h_shannon = -sum(p * math.log(p) for p in probs)
    h_renyi = (1.0 / (1.0 - alpha)) * math.log(sum(p**alpha for p in probs))
    max_h = math.log(vocab_used)
    return h_shannon / max_h, h_renyi / max_h


def audit(tokenizer_path: Path):
    tok = Tokenizer.from_file(str(tokenizer_path))
    cases = corpus_v4.synthetic_cases()

    eng_counts, v3_counts, v4_counts = Counter(), Counter(), Counter()
    eng_total = v3_total = v4_total = 0

    for genre, prose, tree in cases:
        e_ids = tok.encode(prose, add_special_tokens=False).ids
        w3_ids = tok.encode(prototype_v4.encode_document(genre, tree, use_macros=False), add_special_tokens=False).ids
        w4_ids = tok.encode(prototype_v4.encode_document(genre, tree, use_macros=True), add_special_tokens=False).ids
        eng_counts.update(e_ids)
        v3_counts.update(w3_ids)
        v4_counts.update(w4_ids)
        eng_total += len(e_ids)
        v3_total += len(w3_ids)
        v4_total += len(w4_ids)

    report = {}
    for name, cnt, tot in (("English BPE", eng_counts, eng_total), ("High Grug v0.3 (atomic)", v3_counts, v3_total), ("High Grug v0.4 (macros+SemID)", v4_counts, v4_total)):
        sh, ren = renyi_efficiency(cnt, alpha=2.5)
        report[name] = {
            "total_tokens": tot,
            "mean_tokens_per_doc": round(tot / len(cases), 2),
            "distinct_tokens_used": len(cnt),
            "shannon_efficiency": round(sh, 4),
            "renyi_2_5_efficiency": round(ren, 4),
        }

    heldout_rows = []
    for row in corpus_v4.HELD_OUT:
        e_t = len(tok.encode(row["prose"], add_special_tokens=False).ids)
        c_t = len(tok.encode(row["concise"], add_special_tokens=False).ids)
        w3_t = len(tok.encode(prototype_v4.encode_document(row["genre"], row["clauses"], use_macros=False), add_special_tokens=False).ids)
        w4_t = len(tok.encode(prototype_v4.encode_document(row["genre"], row["clauses"], use_macros=True), add_special_tokens=False).ids)
        heldout_rows.append({
            "suite": row["suite"], "title": row["title"], "genre": row["genre"],
            "full_eng": e_t, "concise_eng": c_t, "v3_wire": w3_t, "v4_wire": w4_t,
            "beats_concise": w4_t < c_t,
        })

    print("=== CORPUS RÉNYI EFFICIENCY (alpha=2.5) & DENSITY AUDIT ===")
    print(json.dumps(report, indent=2))
    print("\n=== HELD-OUT 16-CASE TOKEN DENSITY COMPARISON ===")
    t_eng = t_conc = t_v3 = t_v4 = 0
    for r in heldout_rows:
        t_eng += r["full_eng"]; t_conc += r["concise_eng"]; t_v3 += r["v3_wire"]; t_v4 += r["v4_wire"]
        flag = "WIN" if r["beats_concise"] else "TIE/LOSS"
        print(f"  [{r['suite']:11s}] {r['title']:26s} | eng={r['full_eng']:2d} conc={r['concise_eng']:2d} v3={r['v3_wire']:2d} -> v4={r['v4_wire']:2d} ({flag})")
    print(f"\nTOTAL (16 held-out): eng={t_eng} | concise={t_conc} | v3={t_v3} | v4={t_v4}")
    print(f"v0.4 savings: {100*(t_eng-t_v4)/t_eng:.1f}% vs full English, {100*(t_conc-t_v4)/t_conc:.1f}% vs concise English, {100*(t_v3-t_v4)/t_v3:.1f}% vs v0.3!")


if __name__ == "__main__":
    audit(Path("/tmp/opencode/hgs-prose-proof/tokenizer.json"))
