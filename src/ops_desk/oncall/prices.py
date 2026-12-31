"""What a model's tokens cost, at Anthropic's list prices.

From https://platform.claude.com/docs/en/about-claude/pricing, read 2026-12-30.
A model that isn't listed has no known price, and its cost is reported as
unknown. Claude Haiku 5.5 is left out on purpose: its price depends on the
length of each prompt, which one flat rate can't express.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from ops_desk.oncall.records import TokenUsage

_MILLION = Decimal(1_000_000)


@dataclass(frozen=True)
class ModelPrice:
    """US dollars per million tokens."""

    uncached_input: Decimal
    # The 5-minute cache, the only one the agent uses.
    cache_write: Decimal
    cache_read: Decimal
    output: Decimal


_SONNET = ModelPrice(Decimal("2"), Decimal("2.50"), Decimal("0.10"), Decimal("10"))
_OPUS = ModelPrice(Decimal("4"), Decimal("5"), Decimal("0.20"), Decimal("20"))

PRICES: dict[str, ModelPrice] = {
    "claude-sonnet-5-5": _SONNET,
    "claude-sonnet-5-6": _SONNET,
    "claude-opus-5-5": _OPUS,
    "claude-opus-5-6": _OPUS,
    "claude-fable-5-2": ModelPrice(Decimal("8"), Decimal("10"), Decimal("0.20"), Decimal("40")),
}


def cost_usd(model: str, tokens: TokenUsage) -> Decimal | None:
    """The cost of `tokens` on `model`, or None if its price isn't known."""
    price = PRICES.get(model)
    if price is None:
        return None
    return (
        tokens.uncached_input * price.uncached_input
        + tokens.cache_write * price.cache_write
        + tokens.cache_read * price.cache_read
        + tokens.output * price.output
    ) / _MILLION
