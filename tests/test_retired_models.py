"""Built-in defaults and aliases must not point at retired Claude models."""

from types import SimpleNamespace
from typing import Any, Dict
from unittest.mock import AsyncMock

import pytest

import evalview.expander
from evalview.adapters.anthropic_adapter import AnthropicAdapter
from evalview.commands.run._adapters import build_adapter
from evalview.core.llm_configs import DEFAULT_MODELS, MODEL_ALIASES, resolve_model_alias
from evalview.core.types import ExpectedBehavior, TestCase, TestInput, Thresholds

# https://platform.claude.com/docs/en/about-claude/model-deprecations
RETIRED_MODELS = {
    "claude-sonnet-4-20250514",  # retired 2026-06-15
    "claude-sonnet-4-5-20250929",  # retired 2026-11-30
    "claude-opus-4-5-20251101",  # retires 2027-01-22
}


@pytest.mark.parametrize(
    "alias, expected",
    [("opus-4.5", "claude-opus-4-6"), ("sonnet-4.5", "claude-sonnet-4-6")],
)
def test_old_alias_resolves_to_supported_model(alias: str, expected: str) -> None:
    assert resolve_model_alias(alias) == expected


def test_no_alias_points_at_a_retired_model() -> None:
    assert RETIRED_MODELS.isdisjoint(MODEL_ALIASES.values())


def test_anthropic_adapter_uses_shared_default() -> None:
    assert AnthropicAdapter().model == DEFAULT_MODELS["anthropic"]
    assert DEFAULT_MODELS["anthropic"] not in RETIRED_MODELS


@pytest.mark.parametrize("config", [{}, {"model": {}}])
def test_run_without_a_model_uses_shared_default(
    monkeypatch: pytest.MonkeyPatch, config: Dict[str, Any]
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    adapter = build_adapter("anthropic", None, config, None, False, False)
    assert adapter.model == DEFAULT_MODELS["anthropic"]


async def test_expand_uses_shared_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    expander = evalview.expander.TestExpander(provider="anthropic")
    reply = SimpleNamespace(
        content=[SimpleNamespace(type="text", text='{"tests": [{"name": "v"}]}')]
    )
    create = AsyncMock(return_value=reply)
    expander.client = SimpleNamespace(messages=SimpleNamespace(create=create))
    base = TestCase(
        name="capital",
        input=TestInput(query="What is the capital of France?"),
        expected=ExpectedBehavior(),
        thresholds=Thresholds(min_score=70),
    )

    assert await expander.expand(base, count=1) == [{"name": "v"}]
    assert create.await_args is not None
    assert create.await_args.kwargs["model"] == DEFAULT_MODELS["anthropic"]
