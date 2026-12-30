"""Isolated 540-case retrieval benchmark and optional paid Agent evaluation."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import statistics
import time

from course_agent.knowledge import database
from course_agent.knowledge import embeddings
ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work" / "benchmark"
CARDS = WORK / "cards.txt"
PARAPHRASES = WORK / "paraphrases.txt"
DB = WORK / "benchmark.db"
CASES = WORK / "cases.jsonl"
MANIFEST = WORK / "manifest.json"
LIVE = WORK / "live_results.jsonl"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_lines(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def export_table(results, report):
    columns = ["id", "fact_id", "topic", "question", "expected_source", "reference_answer",
               "extractive_answer", "vector_top3", "bm25_top3", "vector_top1", "vector_recall3",
               "bm25_top1", "bm25_recall3", "extractive_keyword_match"]
    with (WORK / "retrieval_results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in results:
            out = row.copy()
            for key in ("vector_top3", "bm25_top3"):
                out[key] = " | ".join(f'{hit["source"]} ({hit["score"]})' for hit in row[key])
            writer.writerow(out)

    labels = {"SQL": "SQL", "Python": "Python", "LLM": "大模型", "RAG": "RAG",
              "Agent": "Agent", "Engineering": "工程基础"}
    def line(name, stats):
        rates = [f'{stats[key] * 100:.2f}%' for key in
                 ("vector_top1", "vector_recall3", "bm25_top1", "bm25_recall3")]
        return f'| {name} | {stats["questions"]} | {stats["facts"]} | ' + " | ".join(rates) + " |"

    lines = ["# 本地检索评估报告", "",
             "题库为自建合成资料，包含 90 个知识点，每点 6 种问法。问法之间存在相关性。"
             "每题只有一个标注来源。以下为离线检索指标，尚未调用大模型。",
             "", "| 范围 | 问题数 | 知识点数 | 向量 Top 1 | 向量 Recall@3 | BM25 Top 1 | BM25 Recall@3 |",
             "|---|---:|---:|---:|---:|---:|---:|", line("总计", report["summary"])]
    lines.extend(line(labels.get(topic, topic), stats) for topic, stats in report["by_topic"].items())
    lines.extend(["", f'直接取向量首位片段作为答案时，关键词匹配率为 '
                  f'{report["summary"]["extractive_keyword_match"] * 100:.2f}%。'
                  '关键词匹配仅用于初筛，不能视为人工核验的正确率。',
                  "", "逐题数据见 retrieval_results.csv 和 retrieval_results.jsonl。"
                  "模型问答需另行运行 live 命令。", ""])
    (WORK / "report.md").write_text("\n".join(lines), encoding="utf-8")


def read_lines(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def fingerprint():
    digest = hashlib.sha256()
    for path in (CARDS, PARAPHRASES):
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def configure_db():
    # All imported project functions read their module's DB_PATH at call time.
    database.DB_PATH = DB
    embeddings.DB_PATH = DB


def configure_cpu():
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))


def read_cards():
    topic = None
    counts = Counter()
    cards = []
    for line_no, line in enumerate(CARDS.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if line.startswith("@"):
            topic = line[1:]
            if not re.fullmatch(r"[A-Za-z]+", topic):
                raise ValueError(f"Invalid topic at line {line_no}")
            continue
        fields = [part.strip() for part in line.split("|")]
        if not topic or len(fields) != 4 or not all(fields):
            raise ValueError(f"Invalid card at line {line_no}")
        question, alternate, answer, keywords = fields
        groups = [[word.strip() for word in group.split("~")] for group in keywords.split(";")]
        if any(not word for group in groups for word in group):
            raise ValueError(f"Invalid keyword group at line {line_no}")
        counts[topic] += 1
        fact_id = f"{topic}-{counts[topic]:02}"
        cards.append(dict(fact_id=fact_id, topic=topic, question=question, alternate=alternate,
                          answer=answer, keywords=groups, source=f"bench_{fact_id}.md"))
    return cards


def make_cases(cards):
    variants_by_topic = {}
    topic = None
    for line_no, line in enumerate(PARAPHRASES.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if line.startswith("@"):
            topic = line[1:]
            if topic in variants_by_topic:
                raise ValueError(f"Duplicate topic at paraphrase line {line_no}")
            variants_by_topic[topic] = []
            continue
        variants = [q.strip() for q in line.split("|")]
        if topic is None or len(variants) != 4 or not all(variants):
            raise ValueError(f"Invalid paraphrase at line {line_no}")
        variants_by_topic[topic].append(variants)
    counts = Counter(card["topic"] for card in cards)
    if set(counts) != set(variants_by_topic) or any(
            len(variants_by_topic[t]) != n for t, n in counts.items()):
        raise ValueError("Paraphrase topics and counts must match the fact cards")
    positions = Counter()
    rows = []
    for card in cards:
        q, alt = card["question"], card["alternate"]
        topic = card["topic"]
        variants = [q, alt, *variants_by_topic[topic][positions[topic]]]
        positions[topic] += 1
        for number, question in enumerate(variants, 1):
            rows.append({"id": f'{card["fact_id"]}-{number}', "fact_id": card["fact_id"],
                         "topic": card["topic"], "question": question,
                         "expected_source": card["source"], "reference_answer": card["answer"],
                         "keywords": card["keywords"]})
    if len({r["question"] for r in rows}) != len(rows):
        raise ValueError("Duplicate questions in generated benchmark")
    return rows


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    cards = read_cards()
    cases = make_cases(cards)
    configure_db()
    configure_cpu()
    # Replace only the isolated benchmark database, in one transaction.
    with sqlite3.connect(DB) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY, source TEXT NOT NULL, paragraph_no INTEGER NOT NULL,
            content TEXT NOT NULL, normalized TEXT NOT NULL, UNIQUE(source, paragraph_no))""")
        conn.execute("DELETE FROM documents")
        conn.executemany("INSERT INTO documents (source, paragraph_no, content, normalized) VALUES (?, 1, ?, ?)",
                         [(c["source"], c["answer"], c["answer"].casefold()) for c in cards])
    count = embeddings.build_index()
    write_lines(CASES, cases)
    write_json(MANIFEST, {"cards_sha256": fingerprint(), "facts": count, "questions": len(cases),
                          "embedding_model": embeddings.MODEL, "query_prefix": embeddings.QUERY_PREFIX,
                          "topics": dict(Counter(c["topic"] for c in cards))})
    print(f"Prepared {count} fact cards and {len(cases)} questions in {WORK}")


def ensure_prepared():
    if not (MANIFEST.exists() and DB.exists() and CASES.exists()):
        prepare()
        return
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if (manifest.get("cards_sha256") != fingerprint()
            or manifest.get("embedding_model") != embeddings.MODEL
            or manifest.get("query_prefix") != embeddings.QUERY_PREFIX):
        prepare()
    configure_db()


def keyword_match(answer, groups):
    text = answer.casefold()
    return all(any(word.casefold() in text for word in group) for group in groups)


def tokens(text):
    result = []
    for part in re.findall(r"[\u4e00-\u9fff]+|[a-z0-9_]+", text.casefold()):
        if "\u4e00" <= part[0] <= "\u9fff" and len(part) > 1:
            result.extend(part[i:i + 2] for i in range(len(part) - 1))
        else:
            result.append(part)
    return result


class BM25:
    """Simple character-bigram BM25 baseline for Chinese and word tokens for English."""
    def __init__(self, texts, k1=1.5, b=0.75):
        self.docs = [Counter(tokens(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / len(self.lengths) or 1
        self.df = Counter(term for doc in self.docs for term in doc)
        self.k1, self.b = k1, b

    def scores(self, query):
        terms = set(tokens(query))
        n = len(self.docs)
        result = []
        for doc, length in zip(self.docs, self.lengths):
            score = 0.0
            for term in terms:
                tf = doc.get(term, 0)
                if not tf:
                    continue
                df = self.df[term]
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                norm = tf + self.k1 * (1 - self.b + self.b * length / self.avg)
                score += idf * tf * (self.k1 + 1) / norm
            result.append(score)
        return result


def retrieval():
    ensure_prepared()
    configure_cpu()
    import numpy as np

    cases = read_lines(CASES)
    with sqlite3.connect(DB) as conn:
        docs = conn.execute("""SELECT d.source, d.content, e.vector FROM documents d
            JOIN document_embeddings e ON d.id=e.document_id ORDER BY d.id""").fetchall()
    if not docs:
        raise ValueError("Empty benchmark index; run prepare again")
    vectors = np.stack([np.frombuffer(row[2], dtype="<f4") for row in docs])
    model = embeddings.load_model()
    queries = model.encode([embeddings.QUERY_PREFIX + c["question"] for c in cases],
                           batch_size=32, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False)
    similarities = queries @ vectors.T
    lexical = BM25([d[1] for d in docs])
    results = []
    for case, scores in zip(cases, similarities):
        vector_ids = np.argsort(-scores, kind="stable")[:3].tolist()
        bm_scores = lexical.scores(case["question"])
        bm_ids = sorted(range(len(docs)), key=lambda i: -bm_scores[i])[:3]
        def hits(ids, values):
            return [{"source": docs[i][0], "score": round(float(values[i]), 6)} for i in ids]
        expected = case["expected_source"]
        vector_sources = [docs[i][0] for i in vector_ids]
        bm_sources = [docs[i][0] for i in bm_ids]
        answer = docs[vector_ids[0]][1]
        results.append({"id": case["id"], "fact_id": case["fact_id"], "topic": case["topic"],
                        "question": case["question"], "expected_source": expected,
                        "reference_answer": case["reference_answer"],
                        "extractive_answer": answer,
                        "extractive_keyword_match": keyword_match(answer, case["keywords"]),
                        "vector_top3": hits(vector_ids, scores), "bm25_top3": hits(bm_ids, bm_scores),
                        "vector_top1": vector_sources[0] == expected,
                        "vector_recall3": expected in vector_sources,
                        "bm25_top1": bm_sources[0] == expected, "bm25_recall3": expected in bm_sources})
    def summarize(rows):
        return {"questions": len(rows), "facts": len({r["fact_id"] for r in rows}),
                **{key: round(sum(r[key] for r in rows) / len(rows), 4)
                   for key in ("vector_top1", "vector_recall3", "bm25_top1", "bm25_recall3",
                               "extractive_keyword_match")}}
    report = {"method": "Synthetic paired fact cards; six authored, correlated question variants per fact. "
                         "Extractive answers are retrieved text, not LLM responses.",
              "cards_sha256": fingerprint(), "summary": summarize(results),
              "by_topic": {topic: summarize([r for r in results if r["topic"] == topic])
                           for topic in sorted({r["topic"] for r in results})},
              "live_model_answers": 0}
    write_lines(WORK / "retrieval_results.jsonl", results)
    write_json(WORK / "retrieval_report.json", report)
    export_table(results, report)
    print(json.dumps(report["summary"], indent=2))
    print(f"Report: {WORK / 'retrieval_report.json'}")


def live_run(limit, workers):
    """Run the actual Agent. This command makes paid external API requests."""
    from course_agent.core.agent import run_agent
    from course_agent.core.llm_client import LLMClient, LLMError
    from course_agent.core.config import load_dotenv
    from course_agent.core.telemetry import measure

    ensure_prepared()
    configure_cpu()
    load_dotenv()
    key = os.getenv("LLM_API_KEY", "")
    if not key or key == "replace-me":
        raise ValueError("Configure LLM_API_KEY in .env before running live evaluation.")
    model_name = os.getenv("LLM_MODEL", "gpt-4o-mini")
    client = LLMClient(key, os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"), model_name,
                       int(os.getenv("LLM_TIMEOUT_SECONDS", "45")))
    cases = read_lines(CASES)
    digest = fingerprint()
    previous = read_lines(LIVE)
    if any(r.get("cards_sha256") != digest or r.get("model") != model_name for r in previous):
        raise ValueError("Existing live results use another dataset or model. Archive live_results.jsonl before starting a new run.")
    completed = {r["id"] for r in previous if r["status"] == "completed"}
    # Interleave topics and variants so a small trial spans several subjects.
    topics = sorted({case["topic"] for case in cases})
    ordered = []
    for variant in range(1, 7):
        groups = [[c for c in cases if c["topic"] == topic and c["id"].endswith(f"-{variant}")]
                  for topic in topics]
        ordered.extend(c for batch in zip_longest(*groups) for c in batch if c is not None)
    pending = [case for case in ordered if case["id"] not in completed]
    if limit:
        pending = pending[:limit]

    # Warm up once before concurrent requests and serialize local model inference.
    import threading
    from course_agent.knowledge import tools as agent_tools
    embeddings.load_model()
    search_lock = threading.Lock()
    original_search = agent_tools.search_vectors
    def locked_search(*args, **kwargs):
        with search_lock:
            return original_search(*args, **kwargs)
    agent_tools.search_vectors = locked_search

    def evaluate(case):
        row = {"id": case["id"], "fact_id": case["fact_id"], "topic": case["topic"],
               "question": case["question"], "expected_source": case["expected_source"],
               "cards_sha256": digest, "model": model_name}
        fatal = False
        with measure() as metrics:
            try:
                answer = run_agent(case["question"], client,
                                   max_steps=int(os.getenv("AGENT_MAX_STEPS", "5")),
                                   retries=int(os.getenv("AGENT_RETRIES", "1")))
                row["answer"] = answer
                row["keyword_match"] = keyword_match(answer, case["keywords"])
                row["source_mentioned"] = case["expected_source"].casefold() in answer.casefold()
                row["status"] = "completed" if metrics.status == "completed" else metrics.status
            except Exception as exc:
                metrics.status = "failed"
                row["status"] = "failed"
                row["error"] = str(exc)
                fatal = isinstance(exc, LLMError) and not exc.retryable
        row["metrics"] = metrics.report()
        return row, fatal

    finished = 0
    stopped = False
    consecutive_failures = 0
    iterator = iter(pending)
    try:
        with LIVE.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {}
            def submit_next():
                case = next(iterator, None)
                if case is not None:
                    futures[pool.submit(evaluate, case)] = case["id"]
            for _ in range(workers):
                submit_next()
            while futures:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in done:
                    futures.pop(future)
                    row, fatal = future.result()
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    finished += 1
                    consecutive_failures = consecutive_failures + 1 if row["status"] == "failed" else 0
                    stopped = stopped or fatal or consecutive_failures >= 3
                    if finished % 25 == 0:
                        print(f"Recorded {finished}/{len(pending)} new attempts", flush=True)
                if not stopped:
                    for _ in done:
                        submit_next()
    finally:
        agent_tools.search_vectors = original_search
        live_summary()
    if stopped:
        print("Stopped scheduling after a non-retryable error or repeated failures. Check live_results.jsonl.")
    print(f"Recorded {finished} new attempts. Report: {WORK / 'live_summary.json'}")
    return not stopped and finished == len(pending)


def live_summary():
    rows = read_lines(LIVE)
    # Keep the most recent attempt for each question, and count attempts separately.
    latest = {row["id"]: row for row in rows}
    good = [row for row in latest.values() if row["status"] == "completed"]
    metrics = [row["metrics"] for row in rows]
    times = sorted(m["elapsed_seconds"] for m in metrics)
    calls = sum(m["tool_calls"] for m in metrics)
    successes = sum(m["tool_successes"] for m in metrics)
    requests = sum(m["model_requests"] for m in metrics)
    usage = sum(m["responses_with_usage"] for m in metrics)
    costs = [m["estimated_cost_cny"] for m in metrics]
    result = {
        "method": "Actual Agent runs; keyword/source checks are proxies, not human correctness judgments.",
        "cards_sha256": fingerprint(), "question_attempts": len(rows),
        "unique_questions_attempted": len(latest), "completed_questions": len(good),
        "completed_fact_cards": len({r["fact_id"] for r in good}),
        "failed_or_incomplete_questions": len(latest) - len(good),
        "keyword_match_rate": round(sum(r["keyword_match"] for r in good) / len(good), 4) if good else None,
        "source_mention_rate": round(sum(r["source_mentioned"] for r in good) / len(good), 4) if good else None,
        "tool_calls": calls, "tool_success_rate": round(successes / calls, 4) if calls else None,
        "model_requests": requests, "responses_with_usage": usage,
        "input_tokens": sum(m["input_tokens"] for m in metrics),
        "output_tokens": sum(m["output_tokens"] for m in metrics),
        "cache_hit_tokens": sum(m["cache_hit_tokens"] for m in metrics),
        "estimated_cost_cny": round(sum(costs), 8) if costs and all(c is not None for c in costs) else None,
        "mean_seconds": round(statistics.mean(times), 3) if times else None,
        "p95_seconds": times[math.ceil(0.95 * len(times)) - 1] if times else None,
        "note": "Answer rates use the latest completed attempt per question. Usage, tool and timing metrics include every recorded attempt, including retries. Unreported usage can make actual billing higher."
    }
    write_json(WORK / "live_summary.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def audit_live():
    """Export a human review report from saved results without calling the model."""
    rows = read_lines(LIVE)
    if not rows:
        raise ValueError("No live results found. Run live evaluation first.")
    if any(r.get("cards_sha256") != fingerprint() for r in rows):
        raise ValueError("Live results do not match the current question set.")
    cases = {c["id"]: c for c in read_lines(CASES)}
    latest = {r["id"]: r for r in rows}
    if any(key not in cases for key in latest):
        raise ValueError("Live results contain unknown question IDs.")
    good = [r for r in latest.values() if r["status"] == "completed"]
    failed = [r for r in latest.values() if r["status"] != "completed"]
    no_tool = [r for r in good if r["metrics"]["tool_calls"] == 0]
    kw = sum(r["keyword_match"] for r in good)
    source = sum(r["source_mentioned"] for r in good)
    review = []
    for r in latest.values():
        flags = []
        if r["status"] != "completed":
            flags.append("未完成")
        else:
            if not r["keyword_match"]:
                flags.append("关键词未匹配")
            if not r["source_mentioned"]:
                flags.append("未提及标注来源")
            if not r["metrics"]["tool_calls"]:
                flags.append("未调用工具")
        if flags:
            case = cases[r["id"]]
            review.append({"id": r["id"], "topic": r["topic"], "flags": "；".join(flags),
                           "question": r["question"], "reference_answer": case["reference_answer"],
                           "expected_source": r["expected_source"], "answer": r.get("answer", ""),
                           "error": r.get("error", "")})
    columns = ["id", "topic", "flags", "question", "reference_answer", "expected_source", "answer", "error"]
    with (WORK / "live_review_queue.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(review)
    write_json(WORK / "live_audit.json", {
        "attempts": len(rows), "unique_questions": len(latest), "completed": len(good),
        "incomplete": len(failed), "keyword_matches": kw, "source_mentions": source,
        "completed_without_tools": len(no_tool), "review_questions": len(review)
    })
    def rate(n, total):
        return f"{n}/{total}（{n / total:.2%}）" if total else "无"
    lines = ["# 真实 Agent 问答评估复核", "",
             f"已记录 {len(rows)} 次尝试，覆盖 {len(latest)} 条问题，"
             f"完成 {len(good)} 条，未完成 {len(failed)} 条。题库为 90 个知识点的 540 种问法。",
             "", f"- 关键词匹配 {rate(kw, len(good))}",
             f"- 标注来源文件名提及 {rate(source, len(good))}",
             f"- 完成回答中未调用工具 {len(no_tool)} 条。",
             "", "以上匹配率仅衡量文本是否包含指定词语或文件名。"
             "它们无法证明答案正确或引用有依据，需人工核对。未调用工具的回答也需要检查。",
             "", "| 主题 | 完成 | 关键词匹配 | 来源提及 | 未调用工具 |",
             "|---|---:|---:|---:|---:|"]
    for topic in sorted({r["topic"] for r in good}):
        group = [r for r in good if r["topic"] == topic]
        lines.append(f'| {topic} | {len(group)} | {sum(r["keyword_match"] for r in group)} | '
                     f'{sum(r["source_mentioned"] for r in group)} | '
                     f'{sum(r["metrics"]["tool_calls"] == 0 for r in group)} |')
    lines.extend(["", "## 未完成题目", ""])
    lines.extend(f'- {r["id"]}　{r["question"]}　{r.get("error", r["status"])}' for r in failed)
    lines.extend(["", "## 人工复核", "",
                  f"live_review_queue.csv 汇总 {len(review)} 条待检查问题，包含参考答案和模型回答。"
                  "关键词未匹配可能来自同义表达，来源未提及也可能来自文件名格式差异。"
                  "其余回答仍建议按主题抽样核对。",
                  "", "详细用量、耗时和工具成功率见 live_summary.json。"
                  "工具执行成功不代表回答正确。题库问法之间存在相关性，"
                  "结论仅适用于本次自建题库。", ""])
    (WORK / "live_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Review report: {WORK / 'live_report.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="Build the isolated benchmark database and question set")
    sub.add_parser("retrieval", help="Evaluate local vector and BM25 retrieval without API calls")
    live = sub.add_parser("live", help="Run the real Agent through the configured paid model API")
    live.add_argument("--limit", type=int, default=0, help="Maximum new questions; 0 means all")
    live.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    sub.add_parser("summary", help="Summarize the saved live results")
    sub.add_parser("audit", help="Export a review report from saved live results")
    args = parser.parse_args()
    if args.command == "live" and args.limit < 0:
        parser.error("--limit must be nonnegative")
    try:
        if args.command == "prepare":
            prepare()
        elif args.command == "retrieval":
            retrieval()
        elif args.command == "live":
            if not live_run(args.limit, args.workers):
                raise SystemExit(1)
        elif args.command == "summary":
            live_summary()
        else:
            audit_live()
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
