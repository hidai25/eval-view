"""A cost limit must not pass on a guessed price."""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from evalview.adapters.crewai_adapter import CrewAIAdapter
from evalview.adapters.crewai_native_adapter import CrewAINativeAdapter
from evalview.adapters.http_adapter import HTTPAdapter
from evalview.commands.run._adapters import build_adapter
from evalview.commands.shared import _execute_multi_turn_trace
from evalview.core.pricing import has_known_price, unpriced_model
from evalview.core.types import (
    ExpectedBehavior,
    TestCase as TestCaseModel,
    TestInput as TestInputModel,
    Thresholds,
)
from evalview.evaluators.cost_evaluator import CostEvaluator
from evalview.evaluators.evaluator import Evaluator
from evalview.reporters.console_reporter import ConsoleReporter
from evalview.reporters.html_reporter import HTMLReporter

UNKNOWN = "acme-large-1"
TOKENS = {"input": 100_000, "output": 20_000}
# $2.50 / $10.00 per million: 0.25 + 0.20 = $0.45. At the default price: 0.025 + 0.04 = $0.065.
PRICING = {"input_per_1m": 2.50, "output_per_1m": 10.00}


def http_trace(model, response=None, pricing=None):
    config = {"name": model, **({"pricing": pricing} if pricing else {})}
    adapter = HTTPAdapter(endpoint="http://test.com/api", model_config=config)
    now = datetime.now()
    return adapter._parse_response(response or {"response": "ok", "tokens": TOKENS}, now, now)


def evaluate(trace, max_cost):
    test_case = TestCaseModel(
        name="test",
        input=TestInputModel(query="test"),
        expected=ExpectedBehavior(),
        thresholds=Thresholds(min_score=0.0, max_cost=max_cost),
    )
    return CostEvaluator().evaluate(test_case, trace)


@pytest.mark.parametrize("max_cost", [0.10, 1.00])
def test_limit_fails_when_the_price_is_unknown(max_cost):
    result = evaluate(http_trace(UNKNOWN), max_cost)

    assert result.passed is False
    assert result.unpriced_model == UNKNOWN
    assert result.total_cost == pytest.approx(0.065)


@pytest.mark.parametrize("max_cost", [None, float("inf")])
def test_unknown_price_passes_without_a_limit(max_cost):
    result = evaluate(http_trace(UNKNOWN), max_cost)

    assert result.passed is True
    assert result.unpriced_model is None


@pytest.mark.parametrize("max_cost, passed", [(0.50, True), (0.40, False)])
def test_custom_pricing_is_checked_against_the_limit(max_cost, passed):
    result = evaluate(http_trace(UNKNOWN, pricing=PRICING), max_cost)

    assert result.total_cost == pytest.approx(0.45)
    assert result.unpriced_model is None
    assert result.passed is passed


@pytest.mark.parametrize("max_cost, passed", [(0.50, True), (0.40, False)])
def test_known_price_is_checked_against_the_limit(max_cost, passed):
    # command-r-plus costs $2.50 / $10.00 per million
    result = evaluate(http_trace("command-r-plus"), max_cost)

    assert result.total_cost == pytest.approx(0.45)
    assert result.unpriced_model is None
    assert result.passed is passed


def test_cost_reported_by_the_agent_is_used():
    trace = http_trace(UNKNOWN, {"response": "ok", "cost": 0.03, "tokens": TOKENS})

    assert trace.metrics.unpriced_model is None
    assert evaluate(trace, 0.05).passed is True
    assert evaluate(trace, 0.02).passed is False


def test_agent_without_tokens_has_nothing_to_price():
    trace = http_trace(UNKNOWN, {"response": "ok", "tokens": {"input": 0, "output": 0}})

    assert evaluate(trace, 0.05).passed is True


def test_crewai_adapter():
    def metrics(**config):
        adapter = CrewAIAdapter(endpoint="http://test.com/api", model_config=config)
        now = datetime.now()
        # The adapter splits a total into 30% input and 70% output
        return adapter._calculate_metrics({"usage_metrics": {"total_tokens": 100_000}}, [], now, now)

    assert metrics(model=UNKNOWN).unpriced_model == UNKNOWN
    assert metrics(model="gpt-5.4-mini").unpriced_model is None
    priced = metrics(model=UNKNOWN, pricing=PRICING)
    assert priced.unpriced_model is None
    assert priced.total_cost == pytest.approx(0.775)


async def assert_reads_the_configured_price(make_adapter):
    """100K input and 20K output tokens of a model that has no known price."""
    guessed = (await make_adapter(None).execute("hi")).metrics
    assert (guessed.unpriced_model, guessed.total_cost) == (UNKNOWN, pytest.approx(0.065))

    priced = (await make_adapter({"pricing": PRICING}).execute("hi")).metrics
    assert (priced.unpriced_model, priced.total_cost) == (None, pytest.approx(0.45))


@pytest.mark.asyncio
async def test_cohere_adapter():
    pytest.importorskip("cohere")
    tokens = SimpleNamespace(input_tokens=100_000, output_tokens=20_000)
    response = SimpleNamespace(
        message=SimpleNamespace(content=[SimpleNamespace(text="ok")]),
        usage=SimpleNamespace(tokens=tokens),
    )

    def make_adapter(model_config):
        adapter = build_adapter("cohere", None, {}, {"name": UNKNOWN, **(model_config or {})}, False, False)
        adapter.client = SimpleNamespace(chat=AsyncMock(return_value=response))
        return adapter

    with patch.dict("os.environ", {"COHERE_API_KEY": "test"}):
        await assert_reads_the_configured_price(make_adapter)


@pytest.mark.asyncio
async def test_mistral_adapter():
    try:
        import evalview.adapters.mistral_adapter  # noqa: F401
    except ImportError:
        pytest.skip("the Mistral adapter needs mistralai 1.x")
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
        usage=SimpleNamespace(prompt_tokens=100_000, completion_tokens=20_000),
    )

    def make_adapter(model_config):
        adapter = build_adapter("mistral", None, {}, {"name": UNKNOWN, **(model_config or {})}, False, False)
        adapter.client = SimpleNamespace(
            chat=SimpleNamespace(complete_async=AsyncMock(return_value=response))
        )
        return adapter

    with patch.dict("os.environ", {"MISTRAL_API_KEY": "test"}):
        await assert_reads_the_configured_price(make_adapter)


@pytest.mark.asyncio
async def test_crewai_native_adapter():
    usage = SimpleNamespace(prompt_tokens=100_000, completion_tokens=20_000)
    crew = SimpleNamespace(
        agents=[SimpleNamespace(llm=UNKNOWN)],
        kickoff=lambda inputs: SimpleNamespace(raw="ok", tasks_output=[], token_usage=usage),
    )

    await assert_reads_the_configured_price(
        lambda model_config: CrewAINativeAdapter(crew=crew, model_config=model_config)
    )


@pytest.mark.asyncio
async def test_pydantic_ai_adapter():
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import Agent
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.usage import RequestUsage

    from evalview.adapters.pydantic_ai_adapter import PydanticAIAdapter

    def reply(messages, info):
        return ModelResponse(
            parts=[TextPart(content="ok")],
            usage=RequestUsage(input_tokens=100_000, output_tokens=20_000),
        )

    await assert_reads_the_configured_price(
        lambda model_config: PydanticAIAdapter(
            agent=Agent(FunctionModel(reply, model_name=UNKNOWN)), model_config=model_config
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("models, expected", [
    (["command-r-plus", UNKNOWN], UNKNOWN),
    ([UNKNOWN, "command-r-plus"], UNKNOWN),
    (["command-r-plus", "command-r-plus"], None),
])
async def test_multi_turn_test_keeps_the_unpriced_model(models, expected):
    adapter = SimpleNamespace(execute=AsyncMock(side_effect=[http_trace(m) for m in models]))
    test_case = TestCaseModel(
        name="two-turns",
        turns=[{"query": "Book a table"}, {"query": "Make it 8pm"}],
        expected=ExpectedBehavior(),
        thresholds=Thresholds(min_score=0.0, max_cost=5.00),
    )

    trace = await _execute_multi_turn_trace(test_case, adapter)

    assert trace.metrics.unpriced_model == expected
    assert evaluate(trace, 5.00).passed is (expected is None)


@pytest.mark.asyncio
async def test_failed_test_says_the_cost_was_not_checked():
    test_case = TestCaseModel(
        name="test",
        input=TestInputModel(query="test"),
        expected=ExpectedBehavior(),
        thresholds=Thresholds(min_score=0.0, max_cost=1.00),
    )
    result = await Evaluator(skip_llm_judge=True).evaluate(test_case, http_trace(UNKNOWN))
    console = ConsoleReporter()

    assert result.passed is False
    assert HTMLReporter()._extract_failure_reasons(result) == [
        f"Cost not checked: no known price for {UNKNOWN}"
    ]
    assert "cost not checked" in console._get_compact_failure_reason(result)
    with console.console.capture() as capture:
        console.print_summary([result])
    output = " ".join(capture.get().split())
    assert f"Cost not checked: no known price for {UNKNOWN}" in output
    assert "Cost exceeded" not in output


@pytest.mark.parametrize("model, known", [
    ("gpt-5.4-mini", True),
    ("command-r-plus-08-2024", True),
    (UNKNOWN, False),
    ("unknown", False),
    ("default", False),
])
def test_has_known_price(model, known):
    assert has_known_price(model) is known
    assert unpriced_model(model, 1) == (None if known else model)
    assert unpriced_model(model) is None
