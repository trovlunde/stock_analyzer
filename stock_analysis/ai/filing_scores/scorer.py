"""The LLM behind the scores: a small protocol and the Claude implementation."""

from dataclasses import dataclass
from datetime import date
from typing import Protocol

from .scoring import OUTPUT_SCHEMA, SYSTEM_PROMPT

DEFAULT_MODEL = "claude-opus-5-6"
# Last day of the training-data cutoff month, from
# https://platform.claude.com/docs/en/models/overview (read 2026-12-28)
TRAINING_CUTOFFS = {
    "claude-fable-5-2": date(2026, 6, 30),
    "claude-opus-5-6": date(2026, 10, 31),
    "claude-sonnet-5-6": date(2026, 10, 31),
    "claude-haiku-5-5": date(2026, 6, 30),
}
# Part of how scores are made: bump PROMPT_VERSION when changing it
EFFORT = "medium"
MAX_OUTPUT_TOKENS = 16_000


@dataclass(frozen=True)
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    # Why the answer must not be used (refusal, cut off, ...); None for a complete answer
    problem: str | None = None


class ScorerUnavailable(RuntimeError):
    """No filing can be scored until this is fixed (credentials, model name, ...)."""


class FilingScorer(Protocol):
    model_id: str
    model_cutoff: date

    def check(self) -> None:
        """Raise `ScorerUnavailable` if requests cannot work at all."""
        ...

    def score(self, message: str) -> Reply:
        """Answer one filing. Raises on errors that may pass (network, overload)."""
        ...


class ClaudeScorer:
    """Scores through the Claude API, without tools.

    A refusal is recorded, not retried on another model: every row must come from the
    model it names, because the training cutoff decides which rows count as evidence.
    """

    def __init__(
        self, model_id: str = DEFAULT_MODEL, model_cutoff: date | None = None, client=None
    ):
        cutoff = model_cutoff or TRAINING_CUTOFFS.get(model_id)
        if cutoff is None:
            raise ScorerUnavailable(
                f"No documented training cutoff on file for '{model_id}'; pass --model-cutoff"
            )
        self.model_id = model_id
        self.model_cutoff = cutoff
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self._client = client

    def check(self) -> None:
        import anthropic

        try:
            self._client.models.retrieve(self.model_id)
        except (
            anthropic.AuthenticationError,
            anthropic.PermissionDeniedError,
            anthropic.NotFoundError,
        ) as error:
            raise ScorerUnavailable(f"Claude API: {error}") from error
        except anthropic.APIError as error:
            raise ScorerUnavailable(f"Claude API cannot be reached: {error}") from error
        except (anthropic.AnthropicError, TypeError) as error:
            # The SDK raises these when it finds no credentials
            raise ScorerUnavailable(
                f"No usable Claude credentials (set ANTHROPIC_API_KEY): {error}"
            ) from error

    def score(self, message: str) -> Reply:
        import anthropic

        try:
            with self._client.messages.stream(
                model=self.model_id,
                max_tokens=MAX_OUTPUT_TOKENS,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": message}],
                output_config={
                    "effort": EFFORT,
                    "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA},
                },
            ) as stream:
                response = stream.get_final_message()
        except (
            anthropic.AuthenticationError,
            anthropic.PermissionDeniedError,
            anthropic.NotFoundError,
        ) as error:
            raise ScorerUnavailable(f"Claude API: {error}") from error

        problem = None
        if response.stop_reason != "end_turn":
            problem = f"stopped with {response.stop_reason}"
            details = getattr(response, "stop_details", None)
            if details is not None:
                problem += f" ({details.category})"
        texts = [block.text for block in response.content if block.type == "text"]
        return Reply(
            text=texts[-1] if texts else "",
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            problem=problem,
        )
