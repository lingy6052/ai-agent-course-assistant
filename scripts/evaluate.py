"""Evaluate local retrieval; optionally run paid end-to-end Agent requests."""
import argparse
import json
import os
import time
from pathlib import Path

from course_agent.core.agent import run_agent
from course_agent.knowledge.embeddings import search_vectors
from course_agent.core.llm_client import LLMClient
from course_agent.core.config import load_dotenv
from course_agent.core.telemetry import measure

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Call the configured LLM API (may incur charges)")
    parser.add_argument("--limit", type=int, default=0, help="Limit live cases; 0 means all")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    cases = json.loads((ROOT / "eval_cases.json").read_text(encoding="utf-8"))
    client = None
    if args.live:
        load_dotenv()
        key = os.getenv("LLM_API_KEY", "")
        if not key or key == "replace-me":
            parser.error("Configure LLM_API_KEY in .env first")
        client = LLMClient(key, os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
                           os.getenv("LLM_MODEL", "deepseek-flash"), int(os.getenv("LLM_TIMEOUT_SECONDS", "45")))
    results = []
    for index, case in enumerate(cases):
        start = time.perf_counter()
        hits = search_vectors(case["question"], top_k=3)
        # Match the annotated passage, since a source file can contain several topics.
        marker = case["passage"]
        matches = [source == case["source"] and marker in text for source, text, _ in hits]
        row = {"question": case["question"], "top1_hit": bool(matches and matches[0]),
               "recall_at_3": int(any(matches)), "retrieval_seconds": round(time.perf_counter() - start, 3),
               "hits": [{"source": s, "text": t, "score": round(v, 4)} for s, t, v in hits]}
        if client and (not args.limit or index < args.limit):
            with measure() as metrics:
                try:
                    answer = run_agent(case["question"], client)
                    row["answer"] = answer
                    row["answer_keyword_match"] = all(any(word.casefold() in answer.casefold() for word in group)
                                                       for group in case["answers"])
                    row["source_mentioned"] = case["source"].casefold() in answer.casefold()
                except Exception as exc:
                    row["error"] = str(exc)
            row["metrics"] = metrics.report()
        results.append(row)
    live = [r for r in results if "metrics" in r]
    summary = {"cases": len(results), "top1_hits": sum(r["top1_hit"] for r in results),
               "recall_at_3": sum(r["recall_at_3"] for r in results) / len(results),
               "live_cases": len(live), "live_keyword_matches": sum(r.get("answer_keyword_match", False) for r in live),
               "live_source_mentions": sum(r.get("source_mentioned", False) for r in live)}
    out = ROOT / "work" / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps({"summary": summary, "cases": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Report: {out / 'report.json'}")


if __name__ == "__main__":
    main()
