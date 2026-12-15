"""Score PolicyPal against 30 test questions.

    python eval/run_eval.py              # search quality only (free, offline)
    python eval/run_eval.py --answers    # also asks Claude (costs about $0.50)

Search quality checks whether the right policy section is found:
  * Hit@1  - a correct section is the very first result
  (some questions have two correct sections, e.g. Sankranti is both a
  holiday rule and a probation-leave question)
  * Hit@5  - the correct section is somewhere in the 5 results Claude reads
  * MRR    - average of 1/position of the correct section (1.0 is perfect)

Answer quality (with --answers) checks each reply for the key fact,
for a citation of the right policy, and that questions NOT covered by
the policies get "I couldn't find this" instead of a made-up answer.
Results are saved to eval/results.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policypal import config  # noqa: E402
from policypal.search import FastEmbedder, PolicyIndex  # noqa: E402

HERE = Path(__file__).resolve().parent
ALL_ACCESS = "HR / Admin"


def section_of(chunk_id: str) -> str:
    """'KP-HR-01-s3-p1' -> 'KP-HR-01-s3'"""
    return chunk_id.rsplit("-p", 1)[0]


def evaluate_search(index: PolicyIndex, cases: list[dict]) -> list[dict]:
    rows = []
    for case in cases:
        result = index.search(case["question"], allowed_policies=["*"])
        found = [section_of(h.chunk_id) for h in result.hits]
        rank = next((i for i, s in enumerate(found, start=1) if s in case["expected"]), None)
        rows.append({"question": case["question"], "expected": case["expected"],
                     "found": found, "rank": rank,
                     "top_score": round(result.hits[0].rerank_score, 2) if result.hits else None})
    return rows


def evaluate_answers(index: PolicyIndex, cases: list[dict]) -> list[dict]:
    from policypal.assistant import PolicyAssistant
    assistant = PolicyAssistant(index)
    rows = []
    for i, case in enumerate(cases, start=1):
        print(f"  [{i}/{len(cases)}] {case['question'][:70]}")
        trace, stream = assistant.answer(case["question"], [], role=ALL_ACCESS)
        answer = "".join(stream)
        low = answer.lower()
        # "a|b" in must_mention means either wording is accepted.
        mentions = all(any(alt.lower() in low for alt in m.split("|")) for m in case["must_mention"])
        if case["expected"]:
            policies = {e.rsplit("-s", 1)[0] for e in case["expected"]}
            cited = any(p.lower() in low for p in policies)
            ok = mentions and cited and not trace.error
        else:
            cited = None
            ok = mentions and not trace.error
        rows.append({"question": case["question"], "answer": answer, "has_key_fact": mentions,
                     "cites_policy": cited, "pass": ok, "error": trace.error,
                     "seconds": round(trace.total_seconds, 1),
                     "input_tokens": trace.input_tokens, "output_tokens": trace.output_tokens})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true", help="also test Claude's answers (uses API credit)")
    args = parser.parse_args()

    cases = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    print("Loading search models...")
    index = PolicyIndex(FastEmbedder())
    if not index.is_ready():
        print("The index is empty. Run `python ingest.py` first.")
        return 1

    answerable = [c for c in cases if c["expected"]]
    search_rows = evaluate_search(index, answerable)
    ranks = [r["rank"] for r in search_rows]
    hit1 = sum(r == 1 for r in ranks) / len(ranks)
    hit5 = sum(r is not None for r in ranks) / len(ranks)
    mrr = sum(1 / r for r in ranks if r) / len(ranks)

    print(f"\nSEARCH QUALITY ({len(answerable)} questions)")
    print(f"  Hit@1: {hit1:.0%}   Hit@5: {hit5:.0%}   MRR: {mrr:.2f}")
    for r in search_rows:
        if r["rank"] != 1:
            print(f"  - rank {r['rank']}: {r['question']}\n      expected {r['expected']}, got {r['found'][:3]}")

    report = {"search": {"hit@1": hit1, "hit@5": hit5, "mrr": mrr, "rows": search_rows}}

    if args.answers:
        print(f"\nANSWER QUALITY (asking {config.CLAUDE_MODEL} {len(cases)} questions)...")
        answer_rows = evaluate_answers(index, cases)
        passed = sum(r["pass"] for r in answer_rows)
        print(f"\n  Passed: {passed}/{len(answer_rows)}")
        for r in answer_rows:
            if not r["pass"]:
                print(f"  - FAILED: {r['question']}\n      {r['error'] or r['answer'][:200]}")
        report["answers"] = {"passed": passed, "total": len(answer_rows), "rows": answer_rows}

    index.close()
    (HERE / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFull results saved to {HERE / 'results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
