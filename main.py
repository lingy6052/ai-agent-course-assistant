"""Command-line entry point."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from agent import run_agent
from llm_client import LLMClient
from telemetry import measure

ROOT = Path(__file__).parent


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Load simple KEY=VALUE lines without an external dependency."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def configure_logging() -> None:
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[logging.FileHandler(log_dir / "agent.log", encoding="utf-8"), logging.StreamHandler(sys.stderr)],
    )


def run_measured(question: str, client: LLMClient, **options) -> str:
    with measure():
        return run_agent(question, client, **options)


def main() -> int:
    load_dotenv()
    configure_logging()
    api_key = os.getenv("LLM_API_KEY", "")
    if not api_key or api_key == "replace-me":
        print("请先复制 .env.example 为 .env，并填写 LLM_API_KEY、LLM_BASE_URL 和 LLM_MODEL。", file=sys.stderr)
        return 2

    client = LLMClient(
        api_key=api_key,
        base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
        model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        timeout=int(os.getenv("LLM_TIMEOUT_SECONDS", "45")),
    )
    max_steps = int(os.getenv("AGENT_MAX_STEPS", "5"))
    retries = int(os.getenv("AGENT_RETRIES", "1"))

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        try:
            print(run_measured(question, client, max_steps=max_steps, retries=retries))
        except (ValueError, RuntimeError) as exc:
            print(f"Agent error: {exc}", file=sys.stderr)
            return 1
        return 0

    print("资料问答 Agent（输入 exit 退出）")
    while True:
        try:
            question = input("你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.casefold() in {"exit", "quit", "退出"}:
            break
        if not question:
            continue
        try:
            print("Agent > " + run_measured(question, client, max_steps=max_steps, retries=retries))
        except (ValueError, RuntimeError) as exc:
            print(f"Agent error: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
