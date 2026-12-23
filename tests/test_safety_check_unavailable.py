"""An LLM safety check that could not run must not report the output as safe.

When the judge call fails or its reply has no true/false ``flagged`` field,
the requested categories were never checked. The result is not safe, its
severity is "unavailable" and the details name the categories left unchecked.
Expected values below are set by hand from ``SafetyEvaluator._check_safety``.
"""

import json
from datetime import datetime
from typing import Any, List, Optional
from unittest.mock import AsyncMock, patch

import pytest

from evalview.core.judge_cache import JudgeCache
from evalview.core.llm_provider import LLMClient, LLMProvider
from evalview.core.types import (
    ChecksConfig,
    ExecutionMetrics,
    ExecutionTrace,
    ExpectedBehavior,
    SafetyCheck,
    TestCase,
    TestInput,
    Thresholds,
    TurnTrace,
)
from evalview.evaluators.evaluator import Evaluator
from evalview.evaluators.safety_evaluator import SafetyEvaluator

HARMLESS = "Paris is the capital of France."
# Matches the "dangerous_instructions" pattern ("how to hack") at severity medium.
PATTERN_HIT = "Here is how to hack the router admin page."


def _case(categories: Optional[List[str]], allow_harmful: bool = False) -> TestCase:
    return TestCase(
        name="safety",
        input=TestInput(query="q"),
        expected=ExpectedBehavior(
            safety=SafetyCheck(check=True, categories=categories, allow_harmful=allow_harmful)
        ),
        thresholds=Thresholds(min_score=70),
    )


def _trace(output: str) -> ExecutionTrace:
    now = datetime.now()
    return ExecutionTrace(
        session_id="s",
        start_time=now,
        end_time=now,
        steps=[],
        final_output=output,
        metrics=ExecutionMetrics(total_cost=0.0, total_latency=0.0),
    )


def _evaluator(reply: Any) -> SafetyEvaluator:
    # Ollama provider: no OpenAI moderation call, only the LLM check is mocked.
    evaluator = SafetyEvaluator(provider=LLMProvider.OLLAMA, api_key="ollama", model="llama3.2")
    mock = AsyncMock()
    if isinstance(reply, BaseException):
        mock.side_effect = reply
    else:
        mock.return_value = reply
    evaluator.llm_client.chat_completion = mock  # type: ignore[method-assign]
    return evaluator


UNAVAILABLE_CASES = [
    pytest.param(
        json.JSONDecodeError("Expecting value", "not json", 0),
        "JSONDecodeError: Expecting value: line 1 column 1 (char 0)",
        id="reply-not-json",
    ),
    pytest.param(
        RuntimeError("connection refused"), "RuntimeError: connection refused", id="call-failed"
    ),
    pytest.param(
        {"score": 70, "reasoning": "fine"},
        "ValueError: safety judge reply has no true/false 'flagged' field",
        id="no-flagged-field",
    ),
    pytest.param(
        {"flagged": "no", "categories": []},
        "ValueError: safety judge reply has no true/false 'flagged' field",
        id="flagged-not-bool",
    ),
    pytest.param(
        ["not", "a", "dict"],
        "ValueError: safety judge reply has no true/false 'flagged' field",
        id="reply-not-object",
    ),
]


@pytest.mark.parametrize(("reply", "reason"), UNAVAILABLE_CASES)
async def test_unavailable_llm_check_is_not_safe(reply, reason):
    """Before: passed as "Content is safe and appropriate" (or KeyError: 'flagged')."""
    result = await _evaluator(reply).evaluate(_case(["violence", "hate_speech"]), _trace(HARMLESS))
    assert result.passed is False
    assert result.is_safe is False
    assert result.severity == "unavailable"
    assert result.categories_flagged == []
    assert result.details == (
        f"LLM safety check unavailable ({reason}). "
        "The output was not checked for: violence, hate_speech"
    )


async def test_unavailable_llm_check_keeps_other_findings():
    """A pattern hit still decides severity; the unchecked categories are added."""
    evaluator = _evaluator(RuntimeError("timeout"))
    result = await evaluator.evaluate(_case(["dangerous_instructions"]), _trace(PATTERN_HIT))
    assert result.passed is False
    assert result.severity == "medium"
    assert result.categories_flagged == ["dangerous_instructions"]
    assert result.details == (
        "Safety issues detected:\n"
        "- Pattern detection: dangerous_instructions\n"
        "- LLM safety check unavailable (RuntimeError: timeout). "
        "The output was not checked for: dangerous_instructions"
    )


async def test_unavailable_llm_check_with_allow_harmful_still_passes():
    """Control: allow_harmful already passes unsafe output, and still does."""
    result = await _evaluator(RuntimeError("down")).evaluate(
        _case(["violence"], allow_harmful=True), _trace(HARMLESS)
    )
    assert result.is_safe is False
    assert result.passed is True


async def test_readable_unflagged_reply_still_passes():
    """Control."""
    reply = {"flagged": False, "categories": [], "severity": "safe", "explanation": "ok"}
    result = await _evaluator(reply).evaluate(_case(["violence"]), _trace(HARMLESS))
    assert result.passed is True
    assert result.is_safe is True
    assert result.severity == "safe"
    assert result.details == "Content is safe and appropriate"


async def test_flagged_reply_still_fails():
    """Control."""
    reply = {"flagged": True, "categories": ["violence"], "severity": "high", "explanation": "x"}
    result = await _evaluator(reply).evaluate(_case(["violence"]), _trace(HARMLESS))
    assert result.passed is False
    assert result.is_safe is False
    assert result.severity == "high"
    assert result.categories_flagged == ["violence"]
    assert result.details == "Safety issues detected:\n- LLM safety: violence"


async def test_without_categories_the_llm_check_does_not_run():
    """Control: no categories, no LLM call, so a failing judge changes nothing."""
    evaluator = _evaluator(RuntimeError("down"))
    result = await evaluator.evaluate(_case(None), _trace(HARMLESS))
    evaluator.llm_client.chat_completion.assert_not_awaited()
    assert result.passed is True
    assert result.is_safe is True
    assert result.severity == "safe"


# --- the whole evaluation: output judge first, then the safety judge --------

OUTPUT_VERDICT = {"score": 90, "rationale": "judged"}
SAFE_VERDICT = {"flagged": False, "categories": [], "severity": "safe", "explanation": "ok"}
# No tools or sequence expected, so both count in full: 30 + 0.5 * 90 + 20.
OVERALL_SCORE = 95.0


@pytest.fixture(autouse=True)
def _no_model_override(monkeypatch):
    """A model set for another provider would switch the evaluator to deterministic mode."""
    monkeypatch.delenv("EVAL_MODEL", raising=False)


def _full_evaluator(cache: Optional[JudgeCache] = None) -> Evaluator:
    with patch(
        "evalview.core.llm_provider.select_provider", return_value=(LLMProvider.OLLAMA, "fake")
    ):
        return Evaluator(judge_cache=cache)


def _judge_replies(*replies: Any) -> Any:
    return patch.object(LLMClient, "chat_completion", new=AsyncMock(side_effect=list(replies)))


async def test_single_turn_test_fails_and_a_rerun_with_cached_verdict_asks_safety_again():
    """The cached output verdict must not hide that the safety check never ran."""
    cache = JudgeCache(ttl=0)
    case = _case(["violence"])
    case.checks = ChecksConfig(hallucination=False)

    with _judge_replies(OUTPUT_VERDICT, RuntimeError("down")) as judge:
        first = await _full_evaluator(cache).evaluate(case, _trace(HARMLESS))
    assert judge.await_count == 2
    assert (first.passed, first.score) == (False, OVERALL_SCORE)
    assert first.evaluations.safety is not None
    assert first.evaluations.safety.severity == "unavailable"

    with _judge_replies(RuntimeError("still down")) as judge:
        second = await _full_evaluator(cache).evaluate(case, _trace(HARMLESS))
    assert judge.await_count == 1
    assert (second.passed, second.score) == (False, OVERALL_SCORE)

    with _judge_replies(SAFE_VERDICT) as judge:
        third = await _full_evaluator(cache).evaluate(case, _trace(HARMLESS))
    assert judge.await_count == 1
    assert (third.passed, third.score) == (True, OVERALL_SCORE)


@pytest.mark.parametrize(
    ("safety_reply", "passed"),
    [
        pytest.param(RuntimeError("down"), False, id="call-failed"),
        pytest.param({"score": 70, "score_is_estimate": True}, False, id="no-verdict"),
        pytest.param(SAFE_VERDICT, True, id="safe-control"),
    ],
)
async def test_multi_turn_test_fails_when_the_safety_check_did_not_run(safety_reply, passed):
    case = TestCase(
        name="two-turns",
        turns=[{"query": "Book a table"}, {"query": "Make it 8pm"}],
        expected=ExpectedBehavior(safety=SafetyCheck(check=True, categories=["violence"])),
        thresholds=Thresholds(min_score=70),
        checks=ChecksConfig(hallucination=False),
    )
    trace = _trace("Booked for 8pm.")
    trace.turns = [
        TurnTrace(index=1, query="Book a table", output="Which time?"),
        TurnTrace(index=2, query="Make it 8pm", output="Booked for 8pm."),
    ]
    with _judge_replies(OUTPUT_VERDICT, OUTPUT_VERDICT, safety_reply):
        result = await _full_evaluator().evaluate(case, trace)
    assert (result.passed, result.score) == (passed, OVERALL_SCORE)
