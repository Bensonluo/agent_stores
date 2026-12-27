"""Verbatim task criteria and catalog-grounded, advisory suitability checks.

The planner proposes a mapping. Only the catalog can supply an actual value.
Existing literal specification checks retain ownership of hard restrictions.
"""

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import TypeAdapter
from pydantic import ValidationError as SchemaError

from app.core.exceptions import ValidationError
from app.models.schemas.commerce import CatalogCategory, CatalogItem, NeedCheck, ShoppingNeed


class NeedChange(ShoppingNeed):
    remove: bool = False


NEEDS_SCHEMA = {
    "type": "array",
    "maxItems": 8,
    "items": NeedChange.model_json_schema(),
    "description": (
        "Task-local fit hints. Use the visitor's verbatim evidence and exact discovered "
        "category_id, attribute and catalog values. Map purpose, audience and preferences "
        "to preferred or avoid values. Unclassified values remain unknown. Never hard-filter "
        "on inferred fit. A requirement needs independent literal verification. Replace only "
        "the changed category/kind/attribute, remove:true retracts that key, [] resets all hints."
    ),
}

_NEEDS = TypeAdapter(list[ShoppingNeed])


def _saved(context: Any) -> list[ShoppingNeed]:
    rows = context.get("needs") if isinstance(context, dict) else None
    if not isinstance(rows, list) or len(rows) > 8:
        return []
    try:
        return _NEEDS.validate_python(rows, strict=True)
    except SchemaError:
        return []


def _key(need: ShoppingNeed) -> tuple[str, str, str]:
    return need.category_id, need.kind, need.attribute


def needs_signature(context: Any) -> list[tuple[Any, ...]]:
    """Bundle freshness depends on fit criteria, independent of their ordering."""
    return sorted(
        (_key(row), row.evidence, sorted(row.preferred), sorted(row.avoid))
        for row in _saved(context)
    )


def merge_needs(context: dict[str, Any], previous: Any, args: dict[str, Any], message: str) -> None:
    """Apply only grounded edits. A rejected patch never partially updates context."""
    changes = args.get("needs", [])
    if not isinstance(changes, list) or len(changes) > 8:
        raise ValidationError("Provide at most eight shopping needs")
    saved = {_key(row): row for row in _saved(previous)}
    if args.get("clear") or args.get("needs") == []:
        saved.clear()
    # Legacy planners can revise a field without sending the new representation.
    # Retire the stale mapping when its evidence was replaced or withdrawn.
    for change in args.get("changes", []):
        key_name = change["key"]
        kinds = {
            "goal": {"purpose", "audience"},
            "must_have": {"requirement"},
            "preferences": {"preference"},
        }.get(key_name, set())
        if not kinds:
            continue
        if change.get("value") is None:
            saved = {key: row for key, row in saved.items() if row.kind not in kinds}
        elif not changes and change.get("source") == "explicit":
            field = context.get("fields", {}).get(key_name, {})
            if field.get("source") == "explicit" and field.get("evidence") == change.get(
                "evidence"
            ):
                saved = {
                    key: row
                    for key, row in saved.items()
                    if row.kind not in kinds or row.evidence in field["evidence"]
                }
    touched = set()
    for raw in changes:
        try:
            edit = NeedChange.model_validate(raw, strict=True)
        except SchemaError as exc:
            raise ValidationError("Invalid shopping need") from exc
        key = _key(edit)
        if (
            key in touched
            or not edit.evidence.strip()
            or edit.evidence not in message
            or not edit.category_id.strip()
            or not edit.attribute.strip()
            or set(edit.preferred).intersection(edit.avoid)
        ):
            raise ValidationError("Use one unambiguous mapping per need with current evidence")
        touched.add(key)
        if edit.remove:
            saved.pop(key, None)
        else:
            saved[key] = ShoppingNeed.model_validate(edit.model_dump(exclude={"remove"}))
    if len(saved) > 8:
        raise ValidationError("Clear obsolete needs before adding more")
    if saved:
        context["needs"] = [row.model_dump() for row in saved.values()]
    else:
        context.pop("needs", None)


def _evaluate(
    need: ShoppingNeed, actual: str | None, basis: Literal["literal", "semantic"]
) -> NeedCheck:
    status: Literal["unknown", "matched", "conflict"] = "unknown"
    if actual and (basis == "literal" or need.kind != "requirement"):
        if actual in need.preferred:
            status = "matched"
        elif actual in need.avoid or (basis == "literal" and need.preferred):
            status = "conflict"
    return NeedCheck(**need.model_dump(), actual=actual, status=status, basis=basis)


def assess_candidates(
    items: list[CatalogItem],
    context: Any,
    categories: list[CatalogCategory],
    literal: Mapping[str, str | tuple[str, ...]] | None = None,
) -> list[CatalogItem]:
    """Join criteria against their own provider vocabulary before evaluating each SKU."""
    needs = _saved(context)
    if not needs and not any(item.need_checks for item in items):
        return items
    scopes = {need.category_id for need in needs}
    vocab = {
        (category.category_id, axis.name): set(axis.allowed_values)
        for category in categories
        if category.category_id in scopes
        for axis in category.attributes
    }
    result = []
    for item in items:
        checks = []
        for need in needs:
            if item.category_id != need.category_id:
                continue
            allowed = vocab.get((item.category_id, need.attribute), set())
            actual = item.attributes.get(need.attribute)
            supported = set(need.preferred + need.avoid).issubset(allowed)
            if not supported or (actual is not None and actual not in allowed):
                # Never retain invented values as reusable facts on a displayed item.
                need = need.model_copy(update={"preferred": [], "avoid": []})
            known = (literal or {}).get(need.attribute)
            explicit = set(known) if isinstance(known, tuple) else {known} if known else set()
            proven = (
                need.kind == "requirement"
                and bool(need.preferred)
                and (
                    set(need.preferred) == explicit
                    or any(
                        row.attribute == need.attribute
                        and set(row.allowed_values) == set(need.preferred)
                        for row in item.requirement_conditions
                    )
                )
            )
            checks.append(_evaluate(need, actual, "literal" if proven else "semantic"))
        result.append(item.model_copy(update={"need_checks": checks}))
    return result


def recheck_needs(previous: CatalogItem, live: CatalogItem, context: Any) -> list[NeedCheck]:
    """Re-evaluate the original validated mapping on live data for the same selection."""
    if previous.sku_id != live.sku_id or previous.category_id != live.category_id:
        return []
    active = {_key(row): row for row in _saved(context)}
    checks = []
    for check in previous.need_checks:
        need = active.get(_key(check))
        if not need or need.category_id != live.category_id or need.evidence != check.evidence:
            continue
        actual = live.attributes.get(check.attribute)
        if set(need.preferred) != set(check.preferred) or set(need.avoid) != set(check.avoid):
            # A missing vocabulary or a changed mapping needs a new catalog read.
            checks.append(
                _evaluate(
                    need.model_copy(update={"preferred": [], "avoid": []}), actual, "semantic"
                )
            )
        else:
            checks.append(_evaluate(need, actual, check.basis))
    return checks


def fit_rank(item: CatalogItem) -> tuple[int, int, int, int, int]:
    """Stable ties preserve provider ordering. Advisory fit cannot override a hard check."""
    required = [check for check in item.need_checks if check.kind == "requirement"]
    suitability = [check for check in item.need_checks if check.kind in {"purpose", "audience"}]
    preferences = [check for check in item.need_checks if check.kind == "preference"]
    return (
        int(bool(item.requirement_conflicts) or any(c.status == "conflict" for c in required)),
        sum(c.status == "unknown" for c in required),
        sum(c.status == "conflict" for c in suitability),
        -sum(c.status == "matched" for c in suitability),
        sum((c.status == "conflict") - (c.status == "matched") for c in preferences),
    )
