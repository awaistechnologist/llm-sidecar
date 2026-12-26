"""Shared value types. Plain dataclasses — no ORM, no framework."""

from __future__ import annotations

from dataclasses import dataclass, field

# Runs on the user's own hardware and bills nothing: Ollama, or a declared
# OpenAI-compatible local server (see local.py).
LOCAL_PREFIXES = ("ollama/", "local/")


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    # Money actually owed for this call. Zero for local inference and for
    # subscription-backed claude/ calls, because in both cases nothing is
    # billed — the ledger adds this up and reporting it as spend would be a
    # lie about the user's bill.
    cost_usd: float = 0.0
    # What the same call would have cost on metered API pricing. Reported by
    # the Claude CLI even under a subscription; kept because "what the
    # subscription saved" is worth seeing, and dropped from the ledger
    # because it is not spend.
    notional_cost_usd: float = 0.0


@dataclass
class Completion:
    """One model response, with a receipt attached."""
    text: str
    model: str
    usage: Usage = field(default_factory=Usage)
    latency_s: float = 0.0
    cached: bool = False
    # Populated when OpenRouter's web plugin retrieved alongside the
    # completion: [{title, url, content}].
    citations: list[dict] = field(default_factory=list)
    # What the model asked to have run, in the OpenAI shape, when the request
    # offered it tools. `text` is often empty then.
    tool_calls: list[dict] = field(default_factory=list)
    # stop | length | tool_calls | content_filter, as the provider said.
    finish_reason: str = "stop"
    # A thinking model's reasoning, when the provider returns it separately.
    reasoning: str = ""
    # The second Mac's name when it ran there (see macs.py), else empty.
    served_by: str = ""

    @property
    def is_local(self) -> bool:
        return self.model.startswith(LOCAL_PREFIXES)


@dataclass
class ModelInfo:
    """A model in the OpenRouter catalogue, or one installed locally (Ollama
    or a local server)."""
    id: str
    name: str
    context_length: int = 0
    prompt_price_per_million: float = 0.0
    completion_price_per_million: float = 0.0
    # On-disk size, for local models only. Cloud entries leave it at zero.
    size_bytes: int = 0
    # Whether it accepts tool definitions. The catalogue says for cloud
    # models; a local one is assumed to until a benchmark shows otherwise.
    tools: bool = True
    # Reads images. Only known for models on local servers that say so.
    vision: bool = False

    @property
    def is_free(self) -> bool:
        return self.prompt_price_per_million == 0.0 and self.completion_price_per_million == 0.0

    @property
    def is_local(self) -> bool:
        return self.id.startswith(LOCAL_PREFIXES)


@dataclass
class Pick:
    """A model that responded to a live pretest just now."""
    model_id: str
    model_name: str
    attempts: list[dict] = field(default_factory=list)


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    published: str = ""
    is_news: bool = False


@dataclass
class Embedding:
    """Vectors for a batch of texts, in the order they were given.

    `dedicated` is False when no purpose-built embedding model was available
    and a chat model was used instead. The vectors are still self-consistent
    and still rank correctly against each other — they are just weaker, and
    the caller deserves to know which it got."""
    vectors: list[list[float]]
    model: str
    dedicated: bool = True

    @property
    def dimensions(self) -> int:
        return len(self.vectors[0]) if self.vectors else 0


@dataclass
class Answer:
    """A question answered from retrieved sources.

    `grounded` is the field that matters: False means the sources did not
    contain the answer, and `text` explains what was missing rather than
    guessing. Callers should branch on it instead of just printing text."""
    question: str
    text: str
    grounded: bool = False
    sources: list[str] = field(default_factory=list)
    caveat: str = ""
    model: str = ""


@dataclass
class ClaimVerdict:
    claim: str
    verdict: str  # supported | contradicted | unverified | not_a_claim
    note: str = ""
    sources: list[str] = field(default_factory=list)


def shorten(text: str, limit: int) -> str:
    """`text` cut to about `limit` characters at a word, with an ellipsis, so
    an error message does not stop mid-word."""
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    head, _, _ = cut.rpartition(" ")
    return (head if len(head) > limit // 2 else cut).rstrip(" ,;:.") + "…"


class SidecarError(Exception):
    """Base for every error this package raises deliberately."""


class NoWorkingModel(SidecarError):
    """Every candidate model was tried and none responded."""

    def __init__(self, message: str, attempts: list[dict] | None = None):
        super().__init__(message)
        self.attempts = attempts or []
