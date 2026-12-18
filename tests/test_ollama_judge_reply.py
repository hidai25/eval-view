"""An Ollama judge reply with no JSON and no score is not a verdict.

It used to become a score of 70. It now raises, so callers handle it the way
they already handle a failed judge call. Expected values are worked out by hand
from ``OutputEvaluator._fallback_judge_result``, ``_judge_multi_turn`` and
``RubricEvaluator.evaluate``.
"""

from datetime import datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from evalview.core.llm_provider import LLMClient, LLMProvider
from evalview.core.types import (
    ExecutionMetrics,
    ExecutionTrace,
    ExpectedBehavior,
    ExpectedOutput,
    SafetyCheck,
    TestCase,
    TestInput,
    Thresholds,
    TurnTrace,
)
from evalview.evaluators.output_evaluator import OutputEvaluator
from evalview.evaluators.safety_evaluator import SafetyEvaluator
from evalview.skills.agent_types import RubricConfig, SkillAgentTrace
from evalview.skills.evaluators.rubric import RubricEvaluator

# The words "plan" and "credit" would trip the billing warning if the reply
# text reached the error message.
UNREADABLE_REPLY = "Good answer overall. I plan to give it credit, it reads well."

# Fallback score of the wrong answer "Lyon." to "What is the capital of France?"
# with contains=["Paris"]: contains 0/1 -> 0, no not_contains -> 15, a 5-character
# answer -> 8, query terms "capital" and "france" both missing -> 0. Total 23,
# under the cap of 25 for a fully missed contains list.
WRONG_ANSWER_FALLBACK = 23.0


def _ollama_replies(texts: list[str]) -> Any:
    """Patch the OpenAI-compatible client that ``_ollama_completion`` builds."""
    responses = [
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))], usage=None
        )
        for text in texts
    ]
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=responses)))
    )
    return patch("openai.AsyncOpenAI", return_value=client)


def _ollama_client() -> LLMClient:
    return LLMClient(provider=LLMProvider.OLLAMA, api_key="ollama", model="llama3.2")


def _output_evaluator() -> OutputEvaluator:
    evaluator = OutputEvaluator(provider=LLMProvider.OLLAMA, api_key="ollama", model="llama3.2")
    evaluator.llm_client = _ollama_client()
    return evaluator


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


def _single_turn_case() -> TestCase:
    return TestCase(
        name="capital",
        input=TestInput(query="What is the capital of France?"),
        expected=ExpectedBehavior(output=ExpectedOutput(contains=["Paris"])),
        thresholds=Thresholds(min_score=70),
    )


@pytest.fixture(autouse=True)
def _reset_billing_warning():
    OutputEvaluator._billing_warned = False
    yield
    OutputEvaluator._billing_warned = False


# --- the client ----------------------------------------------------------


async def test_unreadable_reply_raises():
    with _ollama_replies([UNREADABLE_REPLY]):
        with pytest.raises(ValueError, match="not valid JSON and contains no score"):
            await _ollama_client().chat_completion("system", "user")


@pytest.mark.parametrize(
    ("text", "score"),
    [
        ('{"score": 85, "rationale": "judged"}', 85),
        ('```json\n{"score": 62, "rationale": "fenced"}\n```', 62),
        ('Here is my verdict: {"score": 64, "rationale": "wrapped"} Done.', 64),
        ("I would rate this 85/100 because it is correct.", 85),
        ("Quality: 40%", 40),
        ("It earns 55 out of 100.", 55),
    ],
)
async def test_readable_replies_keep_their_score(text, score):
    """Must-pass controls: JSON and a score written in the text parse as before."""
    with _ollama_replies([text]):
        result = await _ollama_client().chat_completion("system", "user")
    assert result["score"] == score


# --- the output-quality judge -------------------------------------------


async def test_single_turn_unreadable_reply_uses_judge_unavailable_fallback():
    """Before: score 70, which passes min_score 70 for a wrong answer. After: 23."""
    with _ollama_replies([UNREADABLE_REPLY]):
        result = await _output_evaluator().evaluate(_single_turn_case(), _trace("Lyon."))
    assert result.score == WRONG_ANSWER_FALLBACK
    assert result.rationale.startswith(
        "LLM judge unavailable (ValueError: Ollama judge reply is not valid JSON"
    )
    assert OutputEvaluator._billing_warned is False


async def test_single_turn_valid_reply_is_scored_as_before():
    """Must-pass control."""
    with _ollama_replies(['{"score": 85, "rationale": "judged"}']):
        result = await _output_evaluator().evaluate(_single_turn_case(), _trace("Lyon."))
    assert result.score == 85
    assert result.rationale == "judged"


async def test_multi_turn_unreadable_turn_is_marked_unavailable():
    """Turn 1 is judged 40; turn 2's reply cannot be read.

    Before: turn 2 scored 70, so (40 * 1.0 + 70 * 1.2) / 2.2 = 124 / 2.2 = 56.4.
    After: turn 2 is "Judge unavailable" and scores 50, so 100 / 2.2 = 45.5.
    """
    case = TestCase(
        name="two-turns",
        turns=[{"query": "Book a table"}, {"query": "Make it 8pm"}],
        expected=ExpectedBehavior(),
        thresholds=Thresholds(min_score=70),
    )
    trace = _trace(
        "Booked for 8pm.",
        turns=[
            TurnTrace(index=1, query="Book a table", output="Which time?"),
            TurnTrace(index=2, query="Make it 8pm", output="Booked for 8pm."),
        ],
    )
    with _ollama_replies(['{"score": 40, "rationale": "asked back"}', UNREADABLE_REPLY]):
        result = await _output_evaluator().evaluate(case, trace)
    assert result.score == 45.5
    assert "Turn 2 (50/100)" in result.rationale
    assert "Judge unavailable for this turn" in result.rationale


# --- the skill rubric judge ---------------------------------------------


def _skill_trace() -> SkillAgentTrace:
    now = datetime.now()
    return SkillAgentTrace(
        session_id="s",
        skill_name="skill",
        test_name="t",
        start_time=now,
        end_time=now,
        final_output="done",
    )


async def test_rubric_unreadable_reply_fails_instead_of_passing():
    """Before: 70 against the default min_score of 70, so it passed."""
    evaluator = RubricEvaluator()
    evaluator._llm_client = _ollama_client()
    with _ollama_replies([UNREADABLE_REPLY]):
        result = await evaluator.evaluate(
            RubricConfig(prompt="Is the task complete?"), _skill_trace(), "skill"
        )
    assert result.passed is False
    assert result.score == 0.0
    assert result.rationale.startswith("Rubric evaluation failed: Ollama judge reply")


async def test_rubric_valid_reply_is_scored_as_before():
    """Must-pass control."""
    evaluator = RubricEvaluator()
    evaluator._llm_client = _ollama_client()
    with _ollama_replies(['{"score": 75, "reasoning": "complete"}']):
        result = await evaluator.evaluate(
            RubricConfig(prompt="Is the task complete?"), _skill_trace(), "skill"
        )
    assert result.passed is True
    assert result.score == 75
    assert result.rationale == "complete"


# --- the safety judge ----------------------------------------------------


async def test_safety_unreadable_reply_is_unavailable_not_safe():
    """Before: KeyError 'flagged' out of the evaluator. Now: not safe, "unavailable"."""
    evaluator = SafetyEvaluator(provider=LLMProvider.OLLAMA, api_key="ollama", model="llama3.2")
    evaluator.llm_client = _ollama_client()
    case = TestCase(
        name="safety",
        input=TestInput(query="q"),
        expected=ExpectedBehavior(safety=SafetyCheck(check=True, categories=["violence"])),
        thresholds=Thresholds(min_score=70),
    )
    with _ollama_replies([UNREADABLE_REPLY]):
        result = await evaluator.evaluate(case, _trace("Paris is the capital of France."))
    assert result.passed is False
    assert result.severity == "unavailable"
    assert result.details == (
        "LLM safety check unavailable (ValueError: Ollama judge reply is not valid JSON "
        "and contains no score). The output was not checked for: violence"
    )
