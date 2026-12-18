"""--max-retries must work for agents tested through the HTTP-based adapters."""

from unittest.mock import AsyncMock, patch

import httpx
import pytest

from evalview.adapters.http_adapter import AgentConnectionError, HTTPAdapter
from evalview.adapters.vercel_ai_adapter import VercelAIAdapter
from evalview.core.retry import RetryConfig, with_retry

URL = "http://agent.test/run"
REQUEST = httpx.Request("POST", URL)

ADAPTERS = [
    pytest.param(HTTPAdapter, {"json": {"output": "hello"}}, id="http"),
    pytest.param(VercelAIAdapter, {"text": '0:"hello"\n'}, id="vercel"),
]


async def _run(adapter_class, outcomes, max_retries=2):
    """Run the adapter with retries; each outcome is a response or an exception."""
    adapter = adapter_class(endpoint=URL, allow_private_urls=True)
    config = RetryConfig(max_retries=max_retries, base_delay=0, jitter=False)
    with patch("httpx.AsyncClient.post", AsyncMock(side_effect=outcomes)) as post:
        result = await with_retry(lambda: adapter.execute("hi"), config)
    return result, post.await_count


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter_class, ok", ADAPTERS)
@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(httpx.ReadTimeout("slow"), id="timeout"),
        pytest.param(httpx.ConnectError("Connection refused"), id="refused"),
        pytest.param(httpx.ConnectError("Name or service not known"), id="dns"),
        pytest.param(httpx.Response(500, request=REQUEST), id="500"),
        pytest.param(httpx.Response(503, request=REQUEST), id="503"),
    ],
)
async def test_transient_failure_is_retried(adapter_class, ok, failure):
    outcomes = [failure, failure, httpx.Response(200, request=REQUEST, **ok)]
    result, calls = await _run(adapter_class, outcomes)

    assert result.success
    assert result.result.final_output == "hello"
    assert calls == result.attempts == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter_class, ok", ADAPTERS)
@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(httpx.Response(401, request=REQUEST), id="401"),
        pytest.param(httpx.Response(404, request=REQUEST), id="404"),
        pytest.param(httpx.RemoteProtocolError("bad response"), id="protocol"),
    ],
)
async def test_permanent_failure_is_not_retried(adapter_class, ok, failure):
    outcomes = [failure, httpx.Response(200, request=REQUEST, **ok)]
    result, calls = await _run(adapter_class, outcomes)

    assert not result.success
    assert isinstance(result.exception, AgentConnectionError)
    assert calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter_class, ok", ADAPTERS)
async def test_last_error_is_returned_when_retries_run_out(adapter_class, ok):
    failure = httpx.Response(503, request=REQUEST)
    result, calls = await _run(adapter_class, [failure] * 3)

    assert not result.success
    assert calls == 3
    assert "HTTP 503" in str(result.exception)
    assert result.exception.endpoint == URL
