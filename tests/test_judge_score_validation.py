"""Only validated output-quality judge scores may contribute to a verdict."""

import json
from datetime import datetime
from typing import Any, Dict, List
from unittest.mock import AsyncMock, patch

import pytest

from evalview.core.judge_cache import JudgeCache
from evalview.core.llm_provider import LLMClient, LLMProvider
from evalview.core.types import (
    ExecutionMetrics,
    ExecutionTrace,
    ExpectedBehavior,
    ExpectedOutput,
    StepMetrics,
    StepTrace,
    TestCase,
    TestInput,
    Thresholds,
    TurnTrace,
)
from evalview.evaluators.evaluator import Evaluator
from evalview.evaluators.output_evaluator import (
    InvalidJudgeScoreError,
    JudgeUnavailableError,
    OutputEvaluator,
)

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


def _trace(final_output: str, turns: Any = None, steps: Any = None) -> ExecutionTrace:
    now = datetime.now()
    return ExecutionTrace(
        session_id="s",
        start_time=now,
        end_time=now,
        steps=steps or [],
        final_output=final_output,
        metrics=ExecutionMetrics(total_cost=0.0, total_latency=0.0),
        turns=turns,
    )


def _evaluator(
    replies: Any,
    cache: Any = None,
    provider: LLMProvider = LLMProvider.OPENAI,
    model: str = "judge-a",
) -> OutputEvaluator:
    with patch("evalview.evaluators.output_evaluator.LLMClient") as client_cls:
        mock = AsyncMock()
        if isinstance(replies, list):
            mock.side_effect = replies
        else:
            mock.return_value = replies
        client_cls.return_value.chat_completion = mock
        client_cls.return_value.provider = provider
        client_cls.return_value.model = model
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
async def test_unusable_judge_score_is_an_evaluation_error(reply):
    with pytest.raises(InvalidJudgeScoreError):
        await _evaluator(reply).evaluate(_single_turn_case(), _trace("Lyon."))


async def test_missing_score_cannot_pass_on_query_word_overlap():
    case = _single_turn_case()
    case.expected = ExpectedBehavior()
    case.thresholds.min_score = 80
    with patch(
        "evalview.core.llm_provider.select_provider", return_value=(LLMProvider.OPENAI, "fake")
    ):
        evaluator = Evaluator()
    with patch.object(LLMClient, "chat_completion", return_value={"rationale": "missing score"}):
        with pytest.raises(InvalidJudgeScoreError):
            await evaluator.evaluate(case, _trace("The capital of France is Lyon."))


async def test_unparseable_ollama_response_cannot_supply_a_judge_score():
    client = LLMClient(provider=LLMProvider.OLLAMA, api_key="ollama", model="llama3.2")
    reply = client._extract_json_from_text("Unable to evaluate this answer.")
    with pytest.raises(InvalidJudgeScoreError):
        await _evaluator(reply).evaluate(_single_turn_case(), _trace("Lyon."))


@pytest.mark.parametrize("reply", [None, json.JSONDecodeError("invalid JSON", "", 0)])
async def test_malformed_reply_is_an_evaluation_error_on_both_paths(reply):
    with pytest.raises(InvalidJudgeScoreError):
        await _evaluator([reply]).evaluate(_single_turn_case(), _trace("Lyon."))
    with pytest.raises(InvalidJudgeScoreError):
        await _evaluator([{"score": 100}, reply]).evaluate(_multi_turn_case(), _multi_turn_trace())


async def test_unusable_judge_score_is_not_cached():
    cache = JudgeCache(ttl=0)
    evaluator = _evaluator([{"score": 150}, {"score": 40, "rationale": "second call"}], cache)
    with pytest.raises(InvalidJudgeScoreError):
        await evaluator.evaluate(_single_turn_case(), _trace("Lyon."))
    second = await evaluator.evaluate(_single_turn_case(), _trace("Lyon."))
    assert second.score == 40
    assert second.rationale == "second call"


async def test_legacy_placeholder_is_ignored_and_genuine_zero_is_cached(tmp_path):
    path = str(tmp_path / "judge.sqlite")
    # Key produced by the original unversioned cache for this exact input.
    legacy_key = "4a4c821be370ec482bcd6976820403a506a2f72a271baaffa7d23b5d59a39a78"
    JudgeCache(persist_path=path).put(legacy_key, {"score": 0, "rationale": "missing score"})
    evaluator = _evaluator({"score": 0, "rationale": "judged"}, JudgeCache(persist_path=path))
    result = await evaluator.evaluate(_single_turn_case(), _trace("Lyon."))
    assert (result.score, result.rationale) == (0, "judged")
    reopened = _evaluator({"score": 100}, JudgeCache(persist_path=path))
    cached = await reopened.evaluate(_single_turn_case(), _trace("Lyon."))
    assert (cached.score, cached.rationale) == (0, "judged")
    reopened.llm_client.chat_completion.assert_not_awaited()


@pytest.mark.parametrize("judge", [{"model": "judge-b"}, {"provider": LLMProvider.ANTHROPIC}])
async def test_another_judge_does_not_reuse_the_score(judge):
    """The key left out the judge, so a new model got the old model's score (#300)."""
    cache = JudgeCache(ttl=0)
    first = _evaluator({"score": 55, "rationale": "first judge"}, cache)
    await first.evaluate(_single_turn_case(), _trace("Lyon."))
    other = _evaluator({"score": 90, "rationale": "other judge"}, cache, **judge)
    result = await other.evaluate(_single_turn_case(), _trace("Lyon."))
    assert (result.score, result.rationale) == (90, "other judge")


async def test_other_tool_results_do_not_reuse_the_score():
    """The judge treats tool results as ground truth, so they are part of the key."""

    def step(output: str) -> StepTrace:
        return StepTrace(
            step_id="1",
            step_name="search",
            tool_name="search",
            parameters={},
            output=output,
            success=True,
            metrics=StepMetrics(latency=0.0, cost=0.0),
        )

    evaluator = _evaluator(
        [{"score": 90, "rationale": "grounded"}, {"score": 20, "rationale": "contradicted"}],
        JudgeCache(ttl=0),
    )
    scores = [
        (await evaluator.evaluate(_single_turn_case(), _trace("Lyon.", steps=[step(o)]))).score
        for o in ("Lyon", "Paris", "Lyon")
    ]
    assert scores == [90, 20, 90]


async def test_unusable_cached_entry_asks_the_judge_again():
    cache = JudgeCache(ttl=0)
    evaluator = _evaluator(
        [{"score": 10, "rationale": "first"}, {"score": 90, "rationale": "fresh"}], cache
    )
    await evaluator.evaluate(_single_turn_case(), _trace("Lyon."))
    (key,) = cache._memory
    cache.put(key, {"score": 150, "rationale": "stale"})
    result = await evaluator.evaluate(_single_turn_case(), _trace("Lyon."))
    assert result.score == 90
    assert result.rationale == "fresh"
    assert cache.get(key) == {"score": 90, "rationale": "fresh"}


async def test_wrong_answer_cannot_pass_when_the_judge_does_not_run() -> None:
    """Text matching gave this answer 100/100 when the judge call failed (#296)."""
    evaluator = _evaluator([TypeError("unexpected 'temperature'")])
    with pytest.raises(JudgeUnavailableError, match="unexpected 'temperature'"):
        await evaluator.evaluate(
            _single_turn_case(), _trace("The capital of France is Berlin, not Paris.")
        )


async def test_unusable_score_does_not_raise_billing_warning():
    """A score such as 402 is not an HTTP 402 billing error."""
    evaluator = _evaluator({"score": 402, "rationale": "upgrade your plan"})
    with pytest.raises(InvalidJudgeScoreError):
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


async def test_multi_turn_provider_outage_prevents_a_verdict() -> None:
    evaluator = _evaluator([{"score": 100}, RuntimeError("network unavailable")])
    with pytest.raises(JudgeUnavailableError, match="network unavailable"):
        await evaluator.evaluate(_multi_turn_case(), _multi_turn_trace())


@pytest.mark.parametrize("reply", UNUSABLE_REPLIES, ids=lambda r: repr(r.get("score", "missing")))
async def test_multi_turn_unusable_score_prevents_a_verdict(reply):
    evaluator = _evaluator([{"score": 100}, reply])
    with pytest.raises(InvalidJudgeScoreError):
        await evaluator.evaluate(_multi_turn_case(), _multi_turn_trace())
