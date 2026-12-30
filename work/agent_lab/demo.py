"""Run the Agent loop with a scripted model; no API calls are made."""

import copy
import json
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from course_agent.core.agent import run_agent
from course_agent.core.llm_client import LLMError


class ScriptedModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def chat(self, messages, tools):
        self.requests.append(copy.deepcopy(messages))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def tool_request(name, arguments):
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": "call_1", "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }]}


def main():
    answer = {"role": "assistant", "content": "完成"}
    direct = ScriptedModel([answer])
    assert run_agent("你好", direct) == "完成" and len(direct.requests) == 1
    print("通过：直接回答")

    tools = ScriptedModel([tool_request("get_paid_sales", {"month": "2026-11"}), answer])
    assert run_agent("查询11月订单", tools) == "完成"
    assert tools.requests[1][-1]["role"] == "tool"
    assert json.loads(tools.requests[1][-1]["content"])["paid_orders"] >= 3
    print("通过：执行 SQLite 工具并把结果交回模型")

    retry = ScriptedModel([LLMError("临时失败", retryable=True), answer])
    with patch("course_agent.core.agent.time.sleep"):
        assert run_agent("你好", retry, retries=1) == "完成"
    assert len(retry.requests) == 2
    print("通过：临时错误重试")

    permanent = ScriptedModel([LLMError("HTTP 402")])
    try:
        run_agent("你好", permanent, retries=1)
    except LLMError:
        assert len(permanent.requests) == 1
    else:
        raise AssertionError("Expected LLMError")
    print("通过：不可重试错误立即结束")

    unknown = ScriptedModel([tool_request("unknown", {}), answer])
    run_agent("你好", unknown)
    assert "Tool error" in unknown.requests[1][-1]["content"]
    print("通过：未注册工具返回错误")

    loop = ScriptedModel([tool_request("unknown", {})])
    assert "最大轮数" in run_agent("你好", loop, max_steps=1)
    print("通过：达到轮数上限后结束")


if __name__ == "__main__":
    main()
