"""Runs that raise or time out count as failed runs in statistical mode.

The agent and judge are canned and the expected values are worked out by hand.
"""

import io
import json
from datetime import datetime
from types import SimpleNamespace

import httpx
import pytest
from rich.console import Console

from evalview.commands.run._executor import _execute_statistical
from evalview.commands.run._runner import run_sequential
from evalview.core.retry import RetryConfig
from evalview.core.types import (
    ContainsChecks,
    CostEvaluation,
    EvaluationResult,
    Evaluations,
    ExecutionMetrics,
    ExecutionTrace,
    ExpectedBehavior,
    LatencyEvaluation,
    OutputEvaluation,
    SequenceEvaluation,
    StatisticalEvaluationResult,
    TestCase,
    TestInput,
    Thresholds,
    ToolEvaluation,
    VarianceConfig,
)
from evalview.evaluators.statistical_evaluator import (
    StatisticalEvaluator,
    compute_flakiness_score,
    compute_statistical_metrics,
)
from evalview.reporters.console_reporter import ConsoleReporter
from evalview.reporters.json_reporter import JSONReporter

PASS, WRONG, TIMEOUT = "pass", "wrong", "timeout"
HEADLINE = [PASS] * 2 + [TIMEOUT] * 8


def scored(passed, score=None, cost=0.01, latency=100.0, tool="lookup"):
    """One finished run. A pass scores 90 and a wrong answer 40 unless stated."""
    score = (90 if passed else 40) if score is None else score
    now = datetime.now()
    return EvaluationResult(
        test_case="refund",
        passed=passed,
        score=score,
        evaluations=Evaluations(
            tool_accuracy=ToolEvaluation(accuracy=1.0, correct=[tool], missing=[], unexpected=[]),
            sequence_correctness=SequenceEvaluation(
                correct=True, expected_sequence=[], actual_sequence=[]
            ),
            output_quality=OutputEvaluation(
                score=score,
                rationale="canned",
                contains_checks=ContainsChecks(),
                not_contains_checks=ContainsChecks(),
            ),
            cost=CostEvaluation(total_cost=cost, threshold=1.0, passed=True),
            latency=LatencyEvaluation(total_latency=latency, threshold=5000, passed=True),
        ),
        trace=ExecutionTrace(
            session_id="s",
            start_time=now,
            end_time=now,
            steps=[],
            final_output="ok",
            metrics=ExecutionMetrics(total_cost=cost, total_latency=latency),
        ),
        timestamp=now,
    )


def make_case(runs, pass_rate=0.8, **variance):
    return TestCase(
        name="refund",
        input=TestInput(query="q"),
        expected=ExpectedBehavior(),
        thresholds=Thresholds(
            min_score=0, variance=VarianceConfig(runs=runs, pass_rate=pass_rate, **variance)
        ),
    )


async def execute(plan, pass_rate=0.8, runs=None, max_retries=0, judge_error_on=None, **variance):
    """Run the `evalview run` statistical path. Exceptions in the plan are raised by the agent."""
    console = Console(width=120, color_system=None, record=True, file=io.StringIO())
    reporter = ConsoleReporter()
    reporter.console = console
    summaries = []
    attempts = iter(plan)

    async def agent():
        outcome = next(attempts)
        if outcome == TIMEOUT:
            raise TimeoutError("agent timed out")
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def judge(test_case, trace, adapter_name=None):
        if trace == judge_error_on:
            raise RuntimeError("judge unavailable")
        return trace if isinstance(trace, EvaluationResult) else scored(trace == PASS)

    def summarize(result, show_individual_runs=False):
        summaries.append(result)
        reporter.print_statistical_summary(result, show_individual_runs=show_individual_runs)

    options = SimpleNamespace(
        evaluator=SimpleNamespace(evaluate=judge),
        retry_config=RetryConfig(max_retries=max_retries, base_delay=0, jitter=False),
        statistical_evaluator=StatisticalEvaluator(),
        stats_reporter=SimpleNamespace(print_statistical_summary=summarize),
        verbose=True,
    )
    case = make_case(runs or len(plan), pass_rate, **variance)
    passed, result = await _execute_statistical(
        case, options, agent, SimpleNamespace(name="canned"), console
    )
    return SimpleNamespace(
        passed=passed, result=result, stats=summaries[0], text=console.export_text()
    )


async def evaluate(plan, pass_rate=0.8):
    """Run the same plan through StatisticalEvaluator.evaluate()."""
    attempts = iter(plan)

    async def execute_fn(test_case):
        outcome = next(attempts)
        if outcome == TIMEOUT:
            raise TimeoutError("agent timed out")
        result = scored(outcome == PASS)
        return result.trace, result

    return await StatisticalEvaluator().evaluate(make_case(len(plan), pass_rate), execute_fn)


async def test_eight_timeouts_and_two_passes_fail_an_80_percent_gate():
    run = await execute(HEADLINE)

    assert run.passed is False and run.result.passed is False
    assert run.stats.passed is False
    assert run.stats.total_runs == 10
    assert run.stats.successful_runs == 2
    assert run.stats.failed_runs == 8
    assert run.stats.pass_rate == 0.2
    assert run.stats.pass_at_k == 0.8926  # 1 - 0.8^10
    assert run.stats.pass_power_k == 0.0  # 0.2^10 = 0.0000001
    # Only the pass rate varies: 0.4 * (1 - |0.2 - 0.5| * 2) = 0.16
    assert run.stats.flakiness.score == 0.16
    assert run.stats.flakiness.category == "low_variance"
    assert run.stats.flakiness.pass_rate == 0.2
    assert run.stats.errored_runs == 8


async def test_aggregate_preserves_individual_run_evidence():
    finished = [scored(True, 90), scored(True, 70)]
    originals = [result.model_dump() for result in finished]
    run = await execute([*finished, TIMEOUT])

    assert run.result.passed is False
    assert run.result.score == 80
    assert (run.result.total_runs, run.result.errored_runs) == (3, 1)
    assert [result.model_dump() for result in run.stats.individual_results] == originals


def test_statistical_evaluator_rejects_negative_error_count():
    with pytest.raises(ValueError, match="errored_runs"):
        StatisticalEvaluator().evaluate_from_results(make_case(2), [scored(True)], errored_runs=-1)


def test_flakiness_rejects_negative_error_count():
    with pytest.raises(ValueError, match="errored_runs"):
        compute_flakiness_score([scored(True)], compute_statistical_metrics([90]), errored_runs=-1)


async def test_evaluate_counts_errored_runs():
    stats = await evaluate(HEADLINE)

    assert stats.passed is False
    assert (stats.total_runs, stats.successful_runs, stats.failed_runs) == (10, 2, 8)
    assert stats.pass_rate == 0.2
    assert stats.errored_runs == 8


async def test_timeouts_and_wrong_answers_give_the_same_pass_rate():
    timeouts = (await execute(HEADLINE)).stats
    wrong = (await execute([PASS] * 2 + [WRONG] * 8)).stats

    for field in ("passed", "total_runs", "failed_runs", "pass_rate", "pass_at_k", "pass_power_k"):
        assert getattr(timeouts, field) == getattr(wrong, field), field
    assert wrong.errored_runs == 0


@pytest.mark.parametrize(("passes", "gate"), [(8, True), (7, False)])
@pytest.mark.parametrize("entry_point", ["run", "evaluate"])
async def test_pass_rate_boundary(entry_point, passes, gate):
    plan = [PASS] * passes + [TIMEOUT] * (10 - passes)
    stats = (await execute(plan)).stats if entry_point == "run" else await evaluate(plan)

    assert stats.pass_rate == passes / 10
    assert stats.passed is gate


async def test_reliability_metrics_use_every_requested_run():
    stats = (await execute([PASS, TIMEOUT, WRONG, PASS])).stats

    assert (stats.total_runs, stats.successful_runs) == (4, 2)
    assert (stats.failed_runs, stats.errored_runs) == (2, 1)
    assert stats.pass_at_k == 0.9375  # 1 - 0.5^4
    assert stats.pass_power_k == 0.0625  # 0.5^4


async def test_statistics_cover_only_finished_runs():
    finished = [scored(True, 90, 0.01, 100.0), scored(True, 70, 0.03, 300.0)]
    stats = (await execute([finished[0], TIMEOUT, finished[1], TIMEOUT], min_mean_score=80)).stats

    assert (stats.score_stats.mean, stats.score_stats.min_value) == (80.0, 70.0)
    assert stats.score_stats.std_dev == 14.1421  # sqrt(10^2 + 10^2)
    assert (stats.cost_stats.mean, stats.cost_stats.min_value) == (0.02, 0.01)
    assert (stats.latency_stats.mean, stats.latency_stats.min_value) == (200.0, 100.0)
    assert len(stats.individual_results) == 2
    # The mean of the finished runs meets min_mean_score, so only the pass rate fails.
    assert stats.failure_reasons == ["Pass rate 50.0% below required 80.0% (2 of 4 runs errored)"]


async def test_tool_patterns_are_compared_between_finished_runs():
    stats = (
        await execute([scored(True, tool="a"), scored(True, tool="b"), TIMEOUT, TIMEOUT])
    ).stats

    # 0.4 for a 50% pass rate, plus 0.1 because both finished runs used different tools.
    assert stats.flakiness.score == 0.5
    assert "errored_runs (2/4 errored)" in stats.flakiness.contributing_factors


async def test_runs_without_errors_are_unchanged():
    run = await execute([PASS] * 9 + [WRONG])

    assert run.passed is True
    assert (run.stats.total_runs, run.stats.failed_runs) == (10, 1)
    assert run.stats.pass_rate == 0.9
    assert run.stats.pass_power_k == 0.3487  # 0.9^10
    assert "errored" not in run.text.lower()
    assert not any("errored" in factor for factor in run.stats.flakiness.contributing_factors)


async def test_all_errored_runs_are_still_an_execution_error():
    with pytest.raises(ValueError, match="All 3 runs failed for refund"):
        await execute([TIMEOUT] * 3)
    with pytest.raises(ValueError, match="All 3 runs failed for test: refund"):
        await evaluate([TIMEOUT] * 3)

    async def execute_fn(test_case):
        run = await execute([TIMEOUT] * 3)
        return run.passed, run.result

    console = Console(file=io.StringIO())
    assert await run_sequential([make_case(3)], execute_fn, console, {}) == ([], 0, 0, 1)


async def test_run_that_recovers_on_retry_is_not_errored():
    refused = httpx.ConnectError("refused")
    stats = (await execute([refused, PASS, PASS], runs=2, max_retries=1)).stats

    assert (stats.total_runs, stats.successful_runs, stats.errored_runs) == (2, 2, 0)
    assert stats.passed is True


async def test_run_that_exhausts_its_retries_is_one_errored_run():
    refused = httpx.ConnectError("refused")
    stats = (await execute([refused, refused, PASS], runs=2, max_retries=1)).stats

    assert (stats.total_runs, stats.successful_runs, stats.failed_runs) == (2, 1, 1)
    assert stats.passed is False
    assert stats.errored_runs == 1


async def test_run_that_cannot_be_judged_is_errored():
    stats = (await execute([PASS, WRONG], judge_error_on=WRONG)).stats

    assert (stats.total_runs, stats.successful_runs, stats.failed_runs) == (2, 1, 1)
    assert stats.errored_runs == 1


async def test_console_summary_shows_errored_runs():
    text = (await execute(HEADLINE)).text

    assert "FAILED" in text
    assert "Total Runs:     10" in text
    assert "Failed:         8" in text
    assert "Errored:        8 (counted as failed, no score)" in text
    assert "Pass rate 20.0% below required 80.0% (8 of 10 runs errored)" in text


async def test_json_results_record_errored_runs(tmp_path):
    run = await execute(HEADLINE)
    path = tmp_path / "results.json"
    JSONReporter.save([run.result], path)

    saved = json.loads(path.read_text(encoding="utf-8"))[0]
    assert saved["passed"] is False
    assert saved["score"] == 90.0  # mean of the two finished runs
    assert (saved["total_runs"], saved["errored_runs"]) == (10, 8)
    assert JSONReporter.load_as_results(path)[0].errored_runs == 8
    assert json.loads(run.stats.model_dump_json())["errored_runs"] == 8


async def test_results_saved_before_the_new_fields_still_load(tmp_path):
    run = await execute([PASS, WRONG])
    old_result = run.result.model_dump(mode="json")
    old_stats = run.stats.model_dump(mode="json")
    for field in ("total_runs", "errored_runs"):
        old_result.pop(field, None)
    old_stats.pop("errored_runs", None)

    path = tmp_path / "old.json"
    path.write_text(json.dumps([old_result]), encoding="utf-8")
    loaded = JSONReporter.load_as_results(path)[0]
    assert loaded.score == 65.0
    assert (loaded.total_runs, loaded.errored_runs) == (None, None)
    assert StatisticalEvaluationResult.model_validate(old_stats).errored_runs == 0
