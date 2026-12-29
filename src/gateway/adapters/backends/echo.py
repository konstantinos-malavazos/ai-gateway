"""A trivial :class:`ModelBackend` that echoes the prompt back.

An unimplemented placeholder from the first slice: ``complete`` raises. It is not wired into the
app; the real backend is :mod:`gateway.adapters.backends.openai_compat`.
"""

from __future__ import annotations

from gateway.domain.models import CompletionRequest, CompletionResult


class EchoBackend:
    """Returns the prompt unchanged. Implements ``ModelBackend``."""

    @property
    def name(self) -> str:
        return "echo"

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        raise NotImplementedError
