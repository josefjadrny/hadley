"""Provider registry."""

from __future__ import annotations

from .base import AgentSpec, Outcome, Provider
from .claude_code import ClaudeCodeProvider

_FACTORIES = {
    "claude-code": ClaudeCodeProvider,
}


def get_provider(name: str) -> Provider:
    try:
        return _FACTORIES[name]()
    except KeyError:
        known = ", ".join(sorted(_FACTORIES))
        raise ValueError(f"unknown provider '{name}' (known: {known})") from None


def known_providers() -> list[str]:
    return sorted(_FACTORIES)


__all__ = ["AgentSpec", "Outcome", "Provider", "get_provider", "known_providers"]
