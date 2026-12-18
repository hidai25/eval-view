"""The output-quality judge must reply with a score from 0 to 100.

A reply without one is not a verdict. Single-turn evaluation falls back to the
deterministic scorer, and a multi-turn judge marks that turn unavailable.

Expected values below are worked out by hand from the scoring rules in
``OutputEvaluator._fallback_judge_result`` and ``_judge_multi_turn``.
"""

from datetime import datetime
from typing import Any, Dict, List
from unittest.mock import AsyncMock, patch

import pytest

from evalview.core.judge_cache import JudgeCache
from evalview.core.types import (
    ExecutionMetrics,
    ExecutionTrace,
    ExpectedBehavior,
    ExpectedOutput,
    TestCase,
    TestInput,
    Thresholds,
    TurnTrace,
)
from evalview.evaluators.output_evaluator import OutputEvaluator

# Fallback score of the wrong answer "Lyon." to "What is the capital of France?"
# with contains=["Paris"]: contains 0/1 -> 0, no not_contains -> 15, a 5-character
# answer -> 8, query terms "capital" and "france" both missing -> 0. That sums to
# 23, and the cap of 25 for a fully missed contains list leaves it at 23.
WRONG_ANSWER_FALLBACK = 23.0

UNUSABLE_REPLIES: List[Dict[str, Any]] = [
    {"score": 150, "rationale": "excellent"},
    {"score": -20, "rationale": "bad"},
    {"score": 100.5, "rationale": "just over"},
    {"score": float("nan"), "rationale": "nan"},
    {"score": float("inf"), "rationale": "inf"},
    {"score": True, "rationale": "bool"},
    {"score": None, "rationale": "null"},
    {"score": "85", "rationale": "string"},
    {"rationale": "no score key"},
]


def _single_turn_case() -> TestCase:
    return TestCase(
        name="capital",
        input=TestInput(query="What is the capital of France?"),
        expected=ExpectedBehavior(output=ExpectedOutput(contains=["Paris"])),
        thresholds=Thresholds(min_score=70),
    )


def _trace(final_output: str, turns: Any = None) -> ExecutionTrace:
    now = datetime.now()
    return ExecutionTrace(
        session_id="s",
        start_time=now,
        end_time=now,
        steps=[],
        final_output=final_output,
        metrics=ExecutionMetrics(total_cost=0.0, total_latency=0.0),
        turns=turns,
    )


def _evaluator(replies: Any, cache: Any = None) -> OutputEvaluator:
    with patch("evalview.evaluators.output_evaluator.LLMClient") as client_cls:
        mock = AsyncMock()
        if isinstance(replies, list):
            mock.side_effect = replies
        else:
            mock.return_value = replies
        client_cls.return_value.chat_completion = mock
        return OutputEvaluator(cache=cache)


@pytest.fixture(autouse=True)
def _reset_billing_warning():
    OutputEvaluator._billing_warned = False
    yield
    OutputEvaluator._billing_warned = False


# --- single turn ---------------------------------------------------------


@pytest.mark.parametrize("score", [0, 100, 72.5, 85])
async def test_valid_judge_score_is_kept(score):
    """Must-pass controls: in-range scores, including both bounds, are used as given."""
    evaluator = _evaluator({"score": score, "rationale": "judged"})
    result = await evaluator.evaluate(_single_turn_case(), _trace("Lyon."))
    assert result.score == score
    assert result.rationale == "judged"


@pytest.mark.parametrize("reply", UNUSABLE_REPLIES, ids=lambda r: repr(r.get("score", "missing")))
async def test_unusable_judge_score_uses_fallback(reply):
    """Must-fail controls: a wrong answer cannot pass on an unusable judge reply."""
    evaluator = _evaluator(reply)
    result = await evaluator.evaluate(_single_turn_case(), _trace("Lyon."))
    assert result.score == WRONG_ANSWER_FALLBACK
    assert "InvalidJudgeScoreError" in result.rationale
    assert "deterministic fallback" in result.rationale


async def test_unusable_judge_score_is_not_cached():
    cache = JudgeCache(ttl=0)
    evaluator = _evaluator([{"score": 150}, {"score": 40, "rationale": "second call"}], cache)
    first = await evaluator.evaluate(_single_turn_case(), _trace("Lyon."))
    second = await evaluator.evaluate(_single_turn_case(), _trace("Lyon."))
    assert first.score == WRONG_ANSWER_FALLBACK
    assert second.score == 40
    assert second.rationale == "second call"


async def test_unusable_cached_entry_asks_the_judge_again():
    """A cache entry written before scores were checked is treated as a miss."""
    cache = JudgeCache(ttl=0)
    evaluator = _evaluator({"score": 90, "rationale": "fresh"}, cache)
    key = JudgeCache.make_key(
        test_name="capital",
        query="What is the capital of France?",
        output_text="Lyon.",
        contains=["Paris"],
        not_contains=None,
    )
    cache.put(key, {"score": 150, "rationale": "stale"})
    result = await evaluator.evaluate(_single_turn_case(), _trace("Lyon."))
    assert result.score == 90
    assert result.rationale == "fresh"
    assert cache.get(key) == {"score": 90, "rationale": "fresh"}


async def test_unusable_score_does_not_raise_billing_warning():
    """A score such as 402 is not an HTTP 402 billing error."""
    evaluator = _evaluator({"score": 402, "rationale": "upgrade your plan"})
    await evaluator.evaluate(_single_turn_case(), _trace("Lyon."))
    assert OutputEvaluator._billing_warned is False


# --- multi turn ----------------------------------------------------------


def _multi_turn_case() -> TestCase:
    return TestCase(
        name="two-turns",
        turns=[{"query": "Book a table"}, {"query": "Make it 8pm"}],
        expected=ExpectedBehavior(),
        thresholds=Thresholds(min_score=70),
    )


def _multi_turn_trace() -> ExecutionTrace:
    return _trace(
        "Booked for 8pm.",
        turns=[
            TurnTrace(index=1, query="Book a table", output="Which time?"),
            TurnTrace(index=2, query="Make it 8pm", output="Booked for 8pm."),
        ],
    )


async def test_multi_turn_valid_scores_are_weighted():
    """Must-pass control: (40 * 1.0 + 90 * 1.2) / 2.2 = 148 / 2.2 = 67.27 -> 67.3."""
    evaluator = _evaluator([{"score": 40}, {"score": 90}])
    result = await evaluator.evaluate(_multi_turn_case(), _multi_turn_trace())
    assert result.score == 67.3


async def test_multi_turn_nan_turn_does_not_count_as_full_marks():
    """Turn 1 scores 40 and turn 2 returns NaN.

    Before: min(100, nan) is 100, so turn 2 got full marks: (40 + 100 * 1.2) / 2.2 = 72.7.
    After: turn 2 is unavailable and scores 50, so (40 + 50 * 1.2) / 2.2 = 45.5.
    """
    evaluator = _evaluator([{"score": 40}, {"score": float("nan")}])
    result = await evaluator.evaluate(_multi_turn_case(), _multi_turn_trace())
    assert result.score == 45.5
    assert "Judge unavailable" in result.rationale


@pytest.mark.parametrize("reply", UNUSABLE_REPLIES, ids=lambda r: repr(r.get("score", "missing")))
async def test_multi_turn_unusable_score_marks_turn_unavailable(reply):
    """Turn 1 scores 40; turn 2 is unusable, so (40 + 50 * 1.2) / 2.2 = 45.5."""
    evaluator = _evaluator([{"score": 40}, reply])
    result = await evaluator.evaluate(_multi_turn_case(), _multi_turn_trace())
    assert result.score == 45.5
    assert "Turn 2 (50/100)" in result.rationale
