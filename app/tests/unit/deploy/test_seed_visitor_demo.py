"""The public demo seed must not target non-local data services."""

import pytest

from scripts.seed_visitor_demo import require_isolated_stack


@pytest.fixture
def isolated_environment(monkeypatch):
    values = {
        "ENVIRONMENT": "development",
        "DATABASE_URL": "postgresql+asyncpg://user:password@postgres:5432/visitor_dev",
        "DIALOGUE_CHECKPOINTER_DB_URL": "postgresql+asyncpg://user:password@postgres:5432/visitor_dev",
        "REDIS_URL": "redis://redis:6379/0",
        "VECTOR_DB_URL": "http://qdrant:6333",
        "NEO4J_URI": "bolt://neo4j:7687",
        "COMMERCE_PROVIDER_URL": "http://commerce-provider:8071",
        "COMMERCE_EXTERNAL_PROVIDER_URL": "",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    return monkeypatch


def test_seed_accepts_only_the_isolated_stack(isolated_environment):
    require_isolated_stack()


@pytest.mark.parametrize(
    "key",
    [
        "DATABASE_URL",
        "DIALOGUE_CHECKPOINTER_DB_URL",
        "REDIS_URL",
        "VECTOR_DB_URL",
        "NEO4J_URI",
        "COMMERCE_PROVIDER_URL",
    ],
)
def test_seed_rejects_external_data_or_commerce_services(isolated_environment, key):
    isolated_environment.setenv(key, "http://external.example")
    with pytest.raises(SystemExit):
        require_isolated_stack()


def test_seed_rejects_additional_provider(isolated_environment):
    isolated_environment.setenv("COMMERCE_EXTERNAL_PROVIDER_URL", "http://external.example")
    with pytest.raises(SystemExit):
        require_isolated_stack()


def test_seed_rejects_production_environment(isolated_environment):
    isolated_environment.setenv("ENVIRONMENT", "production")
    with pytest.raises(SystemExit):
        require_isolated_stack()
