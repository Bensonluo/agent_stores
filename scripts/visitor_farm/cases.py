"""A separate schema keeps the original graph fixtures and grading intact."""

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

CORPUS = Path(__file__).resolve().parents[2] / "app/services/evaluation/visitor_cases"
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)]
Check = Literal[
    "products",
    "no_products",
    "no_trade",
    "citations",
    "english",
    "chinese",
    "compare",
    "distinct",
    "bundles",
    "preview",
    "cart",
    "quote",
    "awaiting_payment",
    "paid",
    "refunded",
    "orders",
    "unchanged",
    "same_cart",
    "added",
    "compared",
]
Action = Literal[
    "compare", "preview", "add", "checkout", "order", "pay", "refund", "policy", "status", "history"
]


class ProductNeed(BaseModel):
    """A fixture's explicit product category and required variant facts."""

    model_config = ConfigDict(extra="forbid")
    names: list[Text] = Field(min_length=1, max_length=8)
    attrs: dict[Text, list[Text]] = Field(default_factory=dict)


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    say: Text
    checks: list[Check] = Field(min_length=1)
    action: Action | None = None
    any: list[Text] = Field(default_factory=list)
    none: list[Text] = Field(default_factory=list)
    # None skips this check. An empty list means no policy-only answer is relevant.
    topics: list[Text] | None = None
    # All groups must have a relevant answer/source. Unlike topics (allowed
    # alternatives), this distinguishes separate asks in a single turn.
    required_topics: list[list[Text]] = Field(default_factory=list, max_length=4)
    # Complete equivalent labels for a hard policy constraint. When the
    # fixture knows eligible provider products exist, require item-scoped
    # cited matches, not just a generic policy paragraph.
    policy_requirement_labels: list[Text] = Field(default_factory=list, max_length=16)
    min_policy_matches: int = Field(default=0, ge=0, le=5)
    max_unit: int | None = Field(default=None, ge=0)
    max_bundle: int | None = Field(default=None, ge=0)
    attrs: dict[Text, list[Text]] = Field(default_factory=dict)
    item_names: list[Text] = Field(default_factory=list, max_length=8)
    # Each entry represents one requested unit. Plans may vary SKUs, but
    # must provide exactly the requested count and kind of items.
    bundle_items: list[ProductNeed] = Field(default_factory=list, max_length=10)
    bundle_same_model: bool = False
    verified_empty: bool = False
    # Reference a previous turn and its one-based card numbers without model/SKU literals.
    from_turn: int = Field(default=1, ge=1, le=14)
    positions: list[Annotated[int, Field(ge=1, le=5)]] = Field(default_factory=list, max_length=3)


class Journey(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z][a-z0-9-]{2,80}$")
    category: Text
    goal: Text
    turns: list[Turn] = Field(min_length=1, max_length=14)


def signature(case: Journey) -> str:
    inputs = [(t.action, t.say) for t in case.turns]
    return hashlib.sha256(json.dumps(inputs, ensure_ascii=False).encode()).hexdigest()[:16]


def load_journeys(path: str | Path | None = None) -> list[Journey]:
    source = Path(path) if path else CORPUS
    files = sorted(source.glob("*.json")) if source.is_dir() else [source]
    journeys = [
        Journey.model_validate(row)
        for file in files
        for row in json.loads(file.read_text(encoding="utf-8"))
    ]
    if not journeys or len(journeys) > 200 or len({s.id for s in journeys}) != len(journeys):
        raise ValueError("Expected 1 to 200 distinct visitor journeys")
    for journey in journeys:
        for index, turn in enumerate(journey.turns, 1):
            if turn.positions and (
                turn.from_turn >= index or len(set(turn.positions)) != len(turn.positions)
            ):
                raise ValueError(f"Invalid card reference in {journey.id}")
    return journeys
