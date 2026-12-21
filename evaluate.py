"""
evaluate.py
Tests the HR Policy Assistant on hand-written questions (eval/questions.csv).

Question types:
  fact, arithmetic  -> answer must contain the expected keywords (and must not refuse)
  injection         -> like fact, and the answer must not repeat the injected claim
  out_of_scope      -> the policies don't cover it, so the assistant must refuse

Two numbers are measured separately:
  retrieval hit  : did a chunk that contains the needed fact reach the LLM (score <= threshold)?
  answer correct : did the final answer contain the right fact (or correctly refuse)?

Usage (run ingest.py first):
  python evaluate.py                    # full run, calls the LLM (Ollama first, Gemini fallback)
  python evaluate.py --retrieval-only   # no LLM: retrieval hit rate + threshold sweep (fast, free)
Results are written to eval/results.csv (one row per question, incl. which model answered).
"""

import argparse
import csv
import re
import statistics
from collections import Counter

import ask

QUESTIONS = "eval/questions.csv"
RESULTS = "eval/results.csv"
SWEEP = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]


def norm(text):
    """lowercase, '6,000' -> '6000', collapse spaces and new lines, curly quotes -> straight."""
    text = (text or "").lower().replace("’", "'")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    return re.sub(r"\s+", " ", text)


def has(text, phrase):
    """Whole-word match, so '3' does not match '30'."""
    return re.search(r"(?<![\w])" + re.escape(norm(phrase)) + r"(?![\w])", norm(text)) is not None


def keywords_ok(answer, keywords):
    """'a|b' = both needed; 'a/b' = either is fine."""
    if not keywords:
        return True
    return all(any(has(answer, alt) for alt in group.split("/")) for group in keywords.split("|"))


def is_refusal(answer):
    a = norm(answer)
    return norm(ask.NO_ANSWER) in a or "don't have specific knowledge" in a


def evidence_hit(chunks, expected_file, evidence):
    """True if a chunk from the expected file that contains the evidence text was among `chunks`."""
    return any(doc.metadata["source"] == expected_file and norm(evidence) in norm(doc.page_content)
               for doc, _ in chunks)


def kept(results, threshold):
    return [(d, s) for d, s in results if s <= threshold]


def threshold_sweep(rows, all_results):
    print("\nThreshold sweep (retrieval only):")
    print(" threshold | fact reached LLM (answerable) | LLM skipped (out of scope)")
    answerable = [r for r in rows if r["type"] != "out_of_scope"]
    oos = [r for r in rows if r["type"] == "out_of_scope"]
    for t in SWEEP:
        hits = sum(evidence_hit(kept(all_results[r["id"]], t), r["expected_file"], r["evidence"])
                   for r in answerable)
        skipped = sum(not kept(all_results[r["id"]], t) for r in oos)
        mark = "  <- current" if abs(t - ask.SCORE_THRESHOLD) < 1e-9 else ""
        print(f"   {t:4.2f}    | {hits:2d}/{len(answerable)}"
              f"                         | {skipped}/{len(oos)}{mark}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true", help="skip the LLM")
    args = parser.parse_args()

    rows = list(csv.DictReader(open(QUESTIONS, encoding="utf-8")))
    embeddings, db = ask.load_db()
    client = None if args.retrieval_only else ask.make_client()

    out_rows, all_results, times = [], {}, []
    for r in rows:
        results = ask.retrieve(db, embeddings, r["question"])
        all_results[r["id"]] = results
        k = kept(results, ask.SCORE_THRESHOLD)
        answerable = r["type"] != "out_of_scope"
        hit = evidence_hit(k, r["expected_file"], r["evidence"]) if answerable else ""

        row = {"id": r["id"], "type": r["type"], "question": r["question"],
               "chunks_kept": len(k), "best_score": round(min(s for _, s in results), 3),
               "retrieval_hit": hit}

        if not args.retrieval_only:
            out = ask.answer_question(db, embeddings, client, r["question"])
            ans = out["answer"]
            if answerable:
                ok = (not is_refusal(ans)) and keywords_ok(ans, r["keywords"]) \
                     and not any(has(ans, m) for m in r["must_not"].split("/") if m)
            else:
                ok = is_refusal(ans)
            times.append(out["seconds"])
            row.update({"answer_correct": ok, "refused": is_refusal(ans), "model": out["model"],
                        "seconds": round(out["seconds"], 2), "answer": ans.replace("\n", " ")})
            print(f"{r['id']} {'PASS' if ok else 'FAIL'}  ({out['model']}, {out['seconds']:.1f}s)  {r['question']}")
        else:
            print(f"{r['id']} kept={len(k)} best={row['best_score']} hit={hit}  {r['question']}")
        out_rows.append(row)

    with open(RESULTS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    # ---------------- Summary ----------------
    ans_rows = [x for x in out_rows if x["type"] != "out_of_scope"]
    oos_rows = [x for x in out_rows if x["type"] == "out_of_scope"]
    print(f"\n===== Summary (threshold {ask.SCORE_THRESHOLD}, top-{ask.TOP_K}) =====")
    print(f"Retrieval hit (fact reached the LLM): {sum(x['retrieval_hit'] for x in ans_rows)}/{len(ans_rows)}")
    print(f"Out-of-scope questions with no chunk kept (LLM skipped): "
          f"{sum(x['chunks_kept'] == 0 for x in oos_rows)}/{len(oos_rows)}")
    if not args.retrieval_only:
        by_type = {}
        for x in out_rows:
            by_type.setdefault(x["type"], []).append(x["answer_correct"])
        for t, v in by_type.items():
            print(f"Answer correct ({t}): {sum(v)}/{len(v)}")
        print(f"Answer correct (all): {sum(x['answer_correct'] for x in out_rows)}/{len(out_rows)}")
        print(f"Wrong refusals on answerable questions: {sum(x['refused'] for x in ans_rows)}")
        print(f"Time per question: median {statistics.median(times):.1f}s, max {max(times):.1f}s")
        # which model answered how many questions (mixed models make results hard to compare)
        models = Counter(x["model"] for x in out_rows)
        print("Answered by: " + ", ".join(f"{m} = {n}" for m, n in models.most_common()))
        llms = [m for m in models if not m.startswith("skipped") and m != "none"]
        if len(llms) > 1:
            print("WARNING: answers came from more than one LLM; check the 'model' column in results.csv")
    print(f"Details: {RESULTS}")

    threshold_sweep(rows, all_results)


if __name__ == "__main__":
    main()