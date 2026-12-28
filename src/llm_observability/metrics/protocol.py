from typing import Any, Protocol

from llm_observability.domain.events import StreamContext, TokenEvent


class TokenMetric(Protocol):
    name: str

    def create_state(self) -> Any: ...

    def on_token(
        self,
        event: TokenEvent,
        context: StreamContext,
        state: Any,
    ) -> dict[str, float]: ...

    def finalize(
        self,
        context: StreamContext,
        state: Any,
    ) -> dict[str, float]: ...
