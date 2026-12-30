"""Per-request Agent metrics, shared with the API client and tool loop."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
import logging
import os
import time

LOGGER = logging.getLogger("course_agent.core.agent.metrics")


@dataclass
class Metrics:
    model_requests: int = 0
    responses_with_usage: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_hit_tokens: int = 0
    tool_calls: int = 0
    tool_successes: int = 0
    status: str = "running"
    elapsed_seconds: float = 0.0

    def report(self):
        data = asdict(self)
        data["elapsed_seconds"] = round(self.elapsed_seconds, 3)
        data["tool_success_rate"] = round(self.tool_successes / self.tool_calls, 3) if self.tool_calls else None
        data["estimated_cost_cny"] = None
        rates = [os.getenv(k) for k in ("PRICE_INPUT_CNY_PER_M", "PRICE_CACHED_CNY_PER_M", "PRICE_OUTPUT_CNY_PER_M")]
        if all(rate is not None for rate in rates) and self.model_requests == self.responses_with_usage:
            try:
                uncached, cached, output = map(float, rates)
                data["estimated_cost_cny"] = round(((self.input_tokens - self.cache_hit_tokens) * uncached
                    + self.cache_hit_tokens * cached + self.output_tokens * output) / 1_000_000, 8)
            except ValueError:
                pass
        return data


ACTIVE = ContextVar("agent_metrics", default=None)


@contextmanager
def measure():
    metrics = Metrics()
    token = ACTIVE.set(metrics)
    start = time.perf_counter()
    try:
        yield metrics
    except Exception:
        metrics.status = "failed"
        raise
    finally:
        metrics.elapsed_seconds = time.perf_counter() - start
        ACTIVE.reset(token)
        LOGGER.info("run_metrics=%s", metrics.report())


def model_request():
    if (metrics := ACTIVE.get()) is not None:
        metrics.model_requests += 1


def model_usage(usage):
    if (metrics := ACTIVE.get()) is not None and isinstance(usage, dict) and "prompt_tokens" in usage and "completion_tokens" in usage:
        metrics.responses_with_usage += 1
        metrics.input_tokens += int(usage["prompt_tokens"])
        metrics.output_tokens += int(usage["completion_tokens"])
        metrics.cache_hit_tokens += int(usage.get("prompt_cache_hit_tokens", 0))


def tool_result(success):
    if (metrics := ACTIVE.get()) is not None:
        metrics.tool_calls += 1
        metrics.tool_successes += int(success)


def set_status(status):
    if (metrics := ACTIVE.get()) is not None:
        metrics.status = status
