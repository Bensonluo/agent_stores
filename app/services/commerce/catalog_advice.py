"""Keep generated product lists in the order visitors see on the cards."""

import re

from app.models.schemas.commerce import CatalogItem

_ORDERED = re.compile(r"^(\s*)(?:\*\*)?\d{1,2}[.)、]\s*")
_SEPARATOR = re.compile(r"[\s:|-]+")
_CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[\w-]+", text.casefold()))


def _row_index(row: str, items: list[CatalogItem]) -> int | None:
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
            index = _row_index(line, items)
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
