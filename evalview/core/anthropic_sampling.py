"""Decide whether an Anthropic request may set ``temperature``.

Two things can reject it:

- the SDK: ``anthropic`` 1.0 removed the parameter, so passing it raises a
  ``TypeError`` before any request is sent;
- the model: Claude 4.7 and later return a 400 for a non-default value.

See https://platform.claude.com/docs/en/about-claude/model-deprecations
"""

from __future__ import annotations

import inspect
import re
from typing import Any, Callable, Dict, Optional, Tuple

# Last Claude generation that accepts a non-default temperature.
_LAST_VERSION_WITH_TEMPERATURE = (4, 6)

# A version part has one or two digits, so release dates (20250929) don't match.
_VERSION_RE = re.compile(r"-(\d{1,2})(?:[-.](\d{1,2}))?(?=-|@|$)")


def _claude_version(model: str) -> Optional[Tuple[int, int]]:
    """Return (major, minor) for a Claude model id, or None if it has no version."""
    match = _VERSION_RE.search(model)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2) or 0)


def model_accepts_temperature(model: str) -> bool:
    """Return True for Claude models up to 4.6.

    Unknown ids return False: leaving the parameter out is always valid,
    sending it to a model that rejects it is not.

    Args:
        model: Claude model id, for example ``claude-sonnet-4-6``

    Returns:
        Whether the model accepts a non-default ``temperature``
    """
    version = _claude_version(model.lower())
    return version is not None and version <= _LAST_VERSION_WITH_TEMPERATURE


def sdk_accepts_temperature(method: Callable[..., Any]) -> bool:
    """Return True if an SDK method takes ``temperature``.

    Args:
        method: ``messages.create`` or ``messages.stream``

    Returns:
        Whether the method can be called with ``temperature``
    """
    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False
    return "temperature" in parameters or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    )


def temperature_kwargs(
    method: Callable[..., Any], model: str, temperature: float
) -> Dict[str, Any]:
    """Build the ``temperature`` argument for an Anthropic request.

    Args:
        method: ``messages.create`` or ``messages.stream``
        model: Claude model id
        temperature: Sampling temperature to send if it is accepted

    Returns:
        ``{"temperature": ...}`` if the SDK and the model accept it, else ``{}``
    """
    if model_accepts_temperature(model) and sdk_accepts_temperature(method):
        return {"temperature": temperature}
    return {}
