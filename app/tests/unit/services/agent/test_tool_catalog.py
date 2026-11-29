"""Generated tool catalog: determinism, counts, registry projection.

The catalog is the scale fixture for tool-selection experiments —
same contract class as the commerce provider's deterministic SKU
catalog. Pinned here: stable counts and order (a size-50 experiment
is a strict prefix of the size-150 one), valid function schemas, and
deterministic fixture handlers.
"""

import pytest

from app.services.agent.tool_catalog import (
    CATALOG_TOTAL_TOOLS,
    DOMAIN_NAMES,
    DOMAIN_SPECS,
    CatalogToolSpec,
    GeneratedToolStore,
    build_generated_registry,
)


class TestCatalogInvariants:
    def test_five_domains_thirty_tools_each(self):
        assert len(DOMAIN_NAMES) == 5
        assert CATALOG_TOTAL_TOOLS == 150
        for domain, specs in DOMAIN_SPECS.items():
            assert len(specs) == 30, f"{domain} must carry 30 tools"

    def test_every_spec_is_valid(self):
        for domain, specs in DOMAIN_SPECS.items():
            for spec in specs:
                assert spec.name.startswith(f"{domain}."), (
                    f"{spec.name} does not live in its own domain"
                )
                assert len(spec.description) >= 10, f"{spec.name} description too thin"
                for _, param_type in spec.params:
                    assert param_type in {"string", "integer", "boolean", "number"}

    def test_names_globally_unique(self):
        names = [spec.name for specs in DOMAIN_SPECS.values() for spec in specs]
        assert len(names) == len(set(names)) == 150

    def test_confusable_pairs_exist_by_design(self):
        """The experiment's core: near-neighbour pairs across domains."""
        all_text = " ".join(spec.description for specs in DOMAIN_SPECS.values() for spec in specs)
        for term in ("退款", "改地址", "投诉"):
            assert term in all_text


class TestInvalidSpecs:
    def test_name_requires_domain_prefix(self):
        with pytest.raises(ValueError):
            CatalogToolSpec(name="no_domain_point", description="x" * 20)

    def test_param_type_whitelist(self):
        with pytest.raises(ValueError):
            CatalogToolSpec(name="logistics.x", description="x" * 20, params=(("a", "float32"),))


class TestRegistryProjection:
    def test_full_build_counts_and_order_stable(self):
        store_a, store_b = GeneratedToolStore(), GeneratedToolStore()
        registry_a = build_generated_registry(store_a)
        registry_b = build_generated_registry(store_b)
        names_a = [tool.name for tool in registry_a.exportable_tools()]
        names_b = [tool.name for tool in registry_b.exportable_tools()]
        assert len(names_a) == 150
        assert names_a == names_b  # deterministic order, not set equality

    def test_truncation_is_strict_prefix(self):
        """Size-50 curve point must be a prefix of the size-150 one."""
        full = [
            tool.name for tool in build_generated_registry(GeneratedToolStore()).exportable_tools()
        ]
        partial = [
            tool.name
            for tool in build_generated_registry(
                GeneratedToolStore(), max_tools=50
            ).exportable_tools()
        ]
        assert partial == full[:50]

    def test_per_domain_truncation(self):
        registry = build_generated_registry(GeneratedToolStore(), per_domain=5)
        assert len(registry.exportable_tools()) == 25  # 5 domains × 5


class TestFixtureHandlers:
    async def test_execute_through_registry_is_deterministic(self):
        store = GeneratedToolStore()
        registry = build_generated_registry(store)
        first = await registry.execute(
            "logistics.trace_shipment_checkpoint", {"shipment_id": "SF1"}
        )
        second = await registry.execute(
            "logistics.trace_shipment_checkpoint", {"shipment_id": "SF2"}
        )
        assert first.success and second.success
        assert first.data["tool"] == "logistics.trace_shipment_checkpoint"
        assert first.data["reference"].endswith("_0001")
        assert second.data["reference"].endswith("_0002")  # sequence, not random
        assert len(store.calls_for("logistics.trace_shipment_checkpoint")) == 2

    async def test_unknown_tool_fails_cleanly(self):
        registry = build_generated_registry(GeneratedToolStore())
        result = await registry.execute("logistics.does_not_exist", {})
        assert not result.success

    def test_schemas_exportable_with_required_params(self):
        registry = build_generated_registry(GeneratedToolStore())
        schemas = registry.to_function_schemas()
        assert len(schemas) == 150
        by_name = {schema["function"]["name"]: schema for schema in schemas}
        trace = by_name["logistics.reschedule_delivery"]
        assert trace["function"]["parameters"]["required"] == ["shipment_id", "new_date"]
        assert trace["function"]["parameters"]["properties"]["new_date"]["type"] == "string"

    def test_schema_filter_by_names(self):
        """The selection layer's narrowed export contract."""
        registry = build_generated_registry(GeneratedToolStore())
        schemas = registry.to_function_schemas(names={"logistics.trace_shipment_checkpoint"})
        names = [schema["function"]["name"] for schema in schemas]
        assert names == ["logistics.trace_shipment_checkpoint"]
        # None keeps full export (the recall-miss fallback).
        assert len(registry.to_function_schemas()) == 150


class TestGoldenSetContract:
    """The eval's input: valid, catalog-backed, confusable-rich."""

    def test_shipped_golden_set_loads_and_matches_catalog(self):
        from app.services.evaluation.tool_selection_eval import load_tool_cases

        cases = load_tool_cases()
        assert len(cases) >= 60
        assert len({case.case_id for case in cases}) == len(cases), "duplicate case ids"
        catalog = {spec.name for specs in DOMAIN_SPECS.values() for spec in specs}
        assert all(case.expected_tool in catalog for case in cases)
        confusable = [case for case in cases if case.category == "confusable"]
        assert len(confusable) >= 30, "near-neighbour pairs are the point of the eval"

    def test_every_domain_is_covered(self):
        from app.services.evaluation.tool_selection_eval import load_tool_cases

        covered = {case.expected_tool.split(".")[0] for case in load_tool_cases()}
        assert covered == set(DOMAIN_NAMES)
