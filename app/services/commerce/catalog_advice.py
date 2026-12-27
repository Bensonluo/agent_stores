"""Keep generated product lists in the order visitors see on the cards."""

import re
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.models.schemas.commerce import CatalogItem

_ORDERED = re.compile(r"^(\s*)(?:\*\*)?\d{1,2}[.)、]\s*")
_SEPARATOR = re.compile(r"[\s:|-]+")
_CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"


class _Recommendation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku_id: str = Field(min_length=1, max_length=128)
    attributes: list[Annotated[str, Field(min_length=1, max_length=64)]] = Field(
        default_factory=list, max_length=3
    )


class _Recommendations(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recommendations: list[_Recommendation] = Field(max_length=3)


def recommendation_payload(text: str) -> bool:
    return '"recommendations"' in text or text.lstrip().startswith(("{", "```json"))


def bound_recommendations(
    text: str, items: list[CatalogItem], *, english: bool, budget_minor: int | None
) -> str:
    """Join model-chosen axes to one immutable candidate window.

    Selection and attributes are references only. Names, amounts and values
    are read together from the current SKU, including on a legacy prose reply.
    """
    choices: dict[str, list[str]] = {}
    if recommendation_payload(text):
        payload = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
        try:
            parsed = _Recommendations.model_validate_json(payload, strict=True)
        except ValidationError:
            return ""
        choices = {row.sku_id: row.attributes for row in parsed.recommendations}
        if not choices or len(choices) != len(parsed.recommendations):
            return ""
    if len({i.sku_id for i in items}) != len(items):
        return ""
    rows = []
    for item in items:
        if choices and item.sku_id not in choices:
            continue
        if (
            item.requirement_conflicts
            or not item.available_quantity
            or (budget_minor is not None and item.unit_price_minor > budget_minor)
            or any(c.status == "conflict" for c in item.need_checks)
        ):
            continue
        keys = choices.get(item.sku_id) or [
            *(c.attribute for c in item.need_checks if c.status == "matched"),
            *(c.attribute for c in item.requirement_conditions),
            *item.attributes,
        ]
        facts = [
            f"{key} · {item.attributes[key]}"
            for key in list(dict.fromkeys(keys))[:3]
            if key in item.attributes
        ]
        amount = item.unit_price_minor
        price = f"¥{amount // 100}.{amount % 100:02d}"
        name = item.name
        if sum(other.name == name for other in items) > 1:
            name = f"{name} [{item.sku_id}]"
        row = " / ".join([name, price, *facts])
        if any(c.status == "unknown" for c in item.need_checks):
            row += " (some criteria unverified)" if english else "（部分条件待核实）"
        rows.append(row)
    return "\n".join(f"- {row}" for row in rows[:3])


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[\w-]+", text.casefold()))


def catalog_row_index(row: str, items: list[CatalogItem]) -> int | None:
    # Match only complete tokens from the known SKU, full name or a unique
    # multi-part name prefix (some answers omit the final category noun).
    tokens = _tokens(row)
    matches = []
    for index, item in enumerate(items):
        name = _tokens(item.name)
        identities = [_tokens(item.sku_id), name]
        if len(name) >= 3:
            identities.append(name[:-1])
        if any(
            key and any(tokens[i : i + len(key)] == key for i in range(len(tokens)))
            for key in identities
        ):
            matches.append(index)
    return matches[0] if len(matches) == 1 else None


def align_catalog_rows(text: str, items: list[CatalogItem]) -> str:
    """Move complete rows, never individual specs or prices.

    Attribute-by-attribute comparisons, ambiguous variants, prose, and
    unrelated tables are left alone. For subsets, show the card number.
    """
    if len(items) < 2:
        return text
    lines = text.split("\n")
    cursor = 0
    while cursor < len(lines):
        start = cursor
        ordered = bool(_ORDERED.match(lines[start]))
        if not ordered and not (
            lines[start].count("|") >= 2
            and start > 0
            and _SEPARATOR.fullmatch(lines[start - 1])
            and "|" in lines[start - 1]
        ):
            cursor += 1
            continue
        rows = []
        while cursor < len(lines):
            line = lines[cursor]
            if not (_ORDERED.match(line) if ordered else line.count("|") >= 2):
                break
            cursor += 1
            if cursor - start > len(items):
                continue
            index = catalog_row_index(line, items)
            if index is not None:
                rows.append((index, line))
        if len(rows) < 2 or len({i for i, _ in rows}) != cursor - start:
            continue
        ranks = [row.strip().lstrip("|").split("|", 1)[0].strip() for _, row in rows]
        numbered = ranks == [str(i) for i in range(1, len(rows) + 1)]
        circled = len(items) <= len(_CIRCLED) and ranks == list(_CIRCLED[: len(rows)])
        for offset, (index, line) in enumerate(sorted(rows)):
            replacement = r"\g<1>" + str(index + 1)
            if ordered:
                line = re.sub(r"^(\s*(?:\*\*)?)\d{1,2}", replacement, line)
            elif numbered or circled:
                # A dedicated rank column must follow the same identifier.
                if circled:
                    replacement = r"\g<1>" + _CIRCLED[index]
                line = re.sub(r"^(\s*\|?\s*)(?:\d{1,2}|[①-⑳])(?=\s*\|)", replacement, line)
            lines[start + offset] = line
    return "\n".join(lines)
