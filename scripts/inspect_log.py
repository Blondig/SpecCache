#!/usr/bin/env python3
"""Inspect SAMPLE_RESULT lines from a run log.

The fastest way to tell a *selection* problem from a *plumbing* problem: if the
predictions are fluent but wrong, the token choice is bad; if they are empty,
truncated, repetitive or garbled, the reconstructed KV is broken and the
selection is beside the point.

    python scripts/inspect_log.py logs/run.log [--n 8]
"""
import argparse
import json
import re
import sys
from collections import Counter


def load(path):
    rows = []
    for line in open(path, encoding="utf-8", errors="replace"):
        if "SAMPLE_RESULT\t" not in line:
            continue
        try:
            rows.append(json.loads(line.split("SAMPLE_RESULT\t", 1)[1]))
        except json.JSONDecodeError:
            pass
    return rows


def looks_degenerate(text):
    """Cheap checks for output that is broken rather than merely wrong."""
    t = (text or "").strip()
    flags = []
    if not t:
        return ["EMPTY"]
    words = t.split()
    if len(words) >= 6:
        top, n = Counter(words).most_common(1)[0]
        if n / len(words) > 0.4:
            flags.append(f"REPEATS({top!r} {n}/{len(words)})")
    # long runs of the same character
    if re.search(r"(.)\1{9,}", t):
        flags.append("CHAR_RUN")
    # very low ratio of printable ascii/CJK
    bad = sum(1 for c in t if not (c.isprintable() or c.isspace()))
    if bad / len(t) > 0.1:
        flags.append("NONPRINTABLE")
    return flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()

    rows = load(args.log)
    if not rows:
        sys.exit(f"no SAMPLE_RESULT lines in {args.log} (was --log_samples set?)")

    scores = [r["score"] for r in rows]
    print(f"samples      : {len(rows)}")
    print(f"mean score   : {sum(scores)/len(scores):.4f}")
    print(f"zero-score   : {sum(1 for s in scores if s == 0)}/{len(rows)}")
    if rows[0].get("realized_ratio") is not None:
        rr = [r["realized_ratio"] for r in rows if r.get("realized_ratio") is not None]
        if rr:
            print(f"realized rho : {sum(rr)/len(rr):.4f}")
    if rows[0].get("num_recompute_tokens") is not None:
        nt = [r["num_recompute_tokens"] for r in rows if r.get("num_recompute_tokens")]
        if nt:
            print(f"recomputed   : {sum(nt)//len(nt)} tokens avg")

    degen = [(r, looks_degenerate(r.get("prediction", ""))) for r in rows]
    broken = [(r, f) for r, f in degen if f]
    print(f"degenerate   : {len(broken)}/{len(rows)}", end="")
    if broken:
        kinds = Counter(f.split("(")[0] for _, fl in broken for f in fl)
        print(f"   {dict(kinds)}")
        print("\n  >>> degenerate output means the reconstructed KV is broken,")
        print("      not that the wrong tokens were selected. <<<")
    else:
        print("   (predictions look well-formed)")

    print(f"\n--- {min(args.n, len(rows))} worst-scoring samples ---")
    for r in sorted(rows, key=lambda r: r["score"])[: args.n]:
        pred = (r.get("prediction") or "").replace("\n", "\\n")
        print(f"\n[{r['sample_idx']}] score={r['score']:.3f}")
        print(f"  gold: {r['answers']}")
        print(f"  pred: {pred[:300]}")


if __name__ == "__main__":
    main()
