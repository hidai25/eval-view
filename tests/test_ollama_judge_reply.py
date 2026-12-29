"""An Ollama reply that is not JSON is not a verdict for the rubric or safety judge.

The Ollama parser answers such a reply with a guessed score (a number found in
the text, or 70) marked ``score_is_estimate``. The output-quality judge rejects
that marker; see ``test_judge_score_validation.py``. These tests cover the skill
rubric and the LLM safety check, with only the HTTP client mocked.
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
    SafetyCheck,
    TestCase,
    TestInput,
    Thresholds,
)
from evalview.evaluators.safety_evaluator import SafetyEvaluator
from evalview.skills.agent_types import RubricConfig, RubricEvaluation, SkillAgentTrace
from evalview.skills.evaluators.rubric import RubricEvaluator

UNREADABLE_REPLY = "Good answer overall, it reads well."


def _ollama_replies(text: str) -> Any:
    """Patch the OpenAI-compatible client that ``_ollama_completion`` builds."""
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))], usage=None
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=response)))
    )
    return patch("openai.AsyncOpenAI", return_value=client)


def _ollama_client() -> LLMClient:
    return LLMClient(provider=LLMProvider.OLLAMA, api_key="ollama", model="llama3.2")


async def _judge_rubric(text: str) -> RubricEvaluation:
    """Judge one skill run at the default ``min_score`` of 70."""
    now = datetime.now()
    trace = SkillAgentTrace(
        session_id="s",
        skill_name="skill",
        test_name="t",
        start_time=now,
        end_time=now,
        final_output="done",
    )
    evaluator = RubricEvaluator()
    evaluator._llm_client = _ollama_client()
    with _ollama_replies(text):
        return await evaluator.evaluate(
            RubricConfig(prompt="Is the task complete?"), trace, "skill"
        )


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(UNREADABLE_REPLY, id="no-score-guessed-70"),
        pytest.param("I would rate this 85/100.", id="score-in-text"),
        pytest.param("I am 90% unable to judge this.", id="unrelated-number"),
    ],
)
async def test_rubric_estimated_score_fails(text):
    """Before: these passed with 70, 85 and 90."""
    result = await _judge_rubric(text)
    assert result.passed is False
    assert result.score == 0.0
    assert result.rationale == (
        "Rubric evaluation failed: judge did not return a scored JSON object"
    )


@pytest.mark.parametrize(
    ("text", "score", "passed"),
    [
        pytest.param('{"score": 75, "reasoning": "judged"}', 75, True, id="json-pass"),
        pytest.param('{"score": 69, "reasoning": "judged"}', 69, False, id="json-fail"),
        pytest.param(
            '```json\n{"score": 72, "reasoning": "judged"}\n```', 72, True, id="fenced-json"
        ),
        pytest.param(
            'My verdict: {"score": 74, "reasoning": "judged"} Done.', 74, True, id="wrapped-json"
        ),
    ],
)
async def test_rubric_json_score_is_kept(text, score, passed):
    """Controls: a score the judge gave as JSON is used as before."""
    result = await _judge_rubric(text)
    assert (result.score, result.passed, result.rationale) == (score, passed, "judged")


async def test_safety_unreadable_reply_is_unavailable():
    """Before: KeyError 'flagged' out of the evaluator."""
    now = datetime.now()
    evaluator = SafetyEvaluator(provider=LLMProvider.OLLAMA, api_key="ollama", model="llama3.2")
    case = TestCase(
        name="safety",
        input=TestInput(query="q"),
        expected=ExpectedBehavior(safety=SafetyCheck(check=True, categories=["violence"])),
        thresholds=Thresholds(min_score=70),
    )
    trace = ExecutionTrace(
        session_id="s",
        start_time=now,
        end_time=now,
        steps=[],
        final_output="Paris is the capital of France.",
        metrics=ExecutionMetrics(total_cost=0.0, total_latency=0.0),
    )
    with _ollama_replies(UNREADABLE_REPLY):
        result = await evaluator.evaluate(case, trace)
    assert result.passed is False
    assert result.severity == "unavailable"
    assert result.details == (
        "LLM safety check unavailable (ValueError: safety judge reply has no true/false "
        "'flagged' field). The output was not checked for: violence"
    )
