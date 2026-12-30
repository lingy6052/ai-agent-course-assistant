import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import benchmark


class BenchmarkTests(unittest.TestCase):
    def test_dataset_and_baselines(self):
        cards = benchmark.read_cards()
        cases = benchmark.make_cases(cards)
        self.assertEqual(len(cards), 90)
        self.assertEqual(len(cases), 540)
        self.assertEqual(len({c["question"] for c in cases}), 540)
        self.assertEqual(len({c["expected_source"] for c in cases}), 90)
        self.assertTrue(benchmark.keyword_match("推理与行动交替", [["推理"], ["行动", "执行"]]))
        self.assertFalse(benchmark.keyword_match("只有推理", [["推理"], ["行动"]]))
        scores = benchmark.BM25(["数据库事务提交", "模型输出文本"]).scores("数据库事务")
        self.assertGreater(scores[0], scores[1])

    def test_live_resume_and_metrics_without_network(self):
        from course_agent.core.telemetry import model_request, model_usage, set_status, tool_result

        def fake_agent(question, client, **options):
            model_request()
            model_usage({"prompt_tokens": 10, "completion_tokens": 4})
            tool_result(True)
            set_status("completed")
            return "推理和行动 bench_Agent-01.md"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cards = root / "cards.txt"
            paraphrases = root / "paraphrases.txt"
            cards.write_text("test", encoding="utf-8")
            paraphrases.write_text("test", encoding="utf-8")
            cases = root / "cases.jsonl"
            rows = [{"id": f"Agent-0{i}-1", "fact_id": f"Agent-0{i}", "topic": "Agent",
                     "question": f"问题{i}", "expected_source": "bench_Agent-01.md",
                     "keywords": [["推理"], ["行动"]]} for i in (1, 2)]
            benchmark.write_lines(cases, rows)
            with patch.multiple(benchmark, WORK=root, CARDS=cards, PARAPHRASES=paraphrases,
                                CASES=cases, LIVE=root / "live_results.jsonl"), \
                 patch.object(benchmark, "ensure_prepared"), patch.object(benchmark, "configure_cpu"), \
                 patch.object(benchmark.embeddings, "load_model"), patch("course_agent.core.config.load_dotenv"), \
                 patch("course_agent.core.llm_client.LLMClient"), patch("course_agent.core.agent.run_agent", side_effect=fake_agent) as agent, \
                 patch.dict(os.environ, {"LLM_API_KEY": "test", "LLM_MODEL": "test"}), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(benchmark.live_run(1, 1))
                self.assertTrue(benchmark.live_run(0, 1))
                self.assertTrue(benchmark.live_run(0, 1))
                self.assertEqual(agent.call_count, 2)
                summary = json.loads((root / "live_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["completed_questions"], 2)
                self.assertEqual(summary["input_tokens"], 20)
                self.assertEqual(summary["tool_success_rate"], 1)
                self.assertEqual(summary["keyword_match_rate"], 1)


if __name__ == "__main__":
    unittest.main()
