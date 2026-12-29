"""
Pytest configuration and fixtures.

This file contains shared fixtures and configuration for all tests.
"""

import asyncio
from collections.abc import AsyncGenerator as AsyncGeneratorType
from collections.abc import Generator
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool

from app.main import create_app
from app.models.database.base import Base

# Test database URL (in-memory SQLite for speed)
TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"


@pytest.fixture(autouse=True)
def offline_guest_embeddings(monkeypatch):
    """Keep local .env credentials out of scripted tests and lifespan warmup."""
    from app.config.settings import settings

    monkeypatch.setattr(settings, "GUEST_INTENT_EMBEDDING_PROVIDER", "local")


@pytest.fixture(scope="session")
def event_loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    """
    Create an instance of the event loop for the test session.

    This fixture is necessary for async tests to work properly.
    """
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="function")
async def test_engine():
    """
    Create a test database engine.

    Uses in-memory SQLite for fast test execution.
    """
    engine = create_async_engine(
        TEST_DATABASE_URL,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    yield engine
    await engine.dispose()


@pytest.fixture(scope="function")
async def db_session(
    test_engine: AsyncEngine,
) -> AsyncGeneratorType[AsyncSession, None]:
    """
    Create a test database session.

    This fixture creates all tables before each test and drops them after.
    """
    # Create all tables
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    # Create session
    async_session_maker = async_sessionmaker(
        test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    async with async_session_maker() as session:
        yield session

    # Drop all tables after test
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


@pytest.fixture
def mock_settings(monkeypatch):
    """
    Mock application settings for testing.

    Ensures tests don't depend on environment variables.
    """
    monkeypatch.setenv("ENVIRONMENT", "testing")
    monkeypatch.setenv("DEBUG", "true")
    monkeypatch.setenv("DATABASE_URL", TEST_DATABASE_URL)
    monkeypatch.setenv("SECRET_KEY", "test-secret-key-for-testing-only")


@pytest.fixture
def mock_llm_service():
    """
    Mock LLM service for testing.

    Prevents actual API calls to LLM providers.
    """
    mock = AsyncMock()
    mock.generate.return_value = "This is a mock LLM response"
    return mock


@pytest.fixture
def mock_vector_service():
    """
    Mock vector database service for testing.

    Prevents actual calls to external vector service.
    """
    mock = AsyncMock()
    mock.search.return_value = [
        {
            "content": "Sample document chunk",
            "score": 0.95,
            "metadata": {"source": "test.pdf", "page": 1},
        },
    ]
    return mock


@pytest.fixture
def sample_user():
    """
    Create a sample user dictionary for testing.
    """
    return {
        "email": "test@example.com",
        "password": "hashed_password",
        "full_name": "Test User",
        "is_active": True,
        "is_admin": False,
    }


@pytest.fixture
def sample_session():
    """
    Create a sample session dictionary for testing.
    """
    return {
        "title": "Test Session",
        "memory_type": "sliding_window",
        "context_window": 10,
    }


@pytest.fixture
def sample_message():
    """
    Create a sample message dictionary for testing.
    """
    return {
        "role": "user",
        "content": "Hello, how are you?",
        "intent": "chitchat",
        "status": "completed",
    }


@pytest.fixture
async def app_client(db_session, monkeypatch):
    """
    Create an async HTTP client for testing FastAPI endpoints.

    This fixture uses the real FastAPI app with a test database.
    """
    # Import here to avoid circular imports
    from redis.exceptions import ConnectionError as RedisConnectionError

    from app.middleware.rate_limiter_redis import _RedisClientHolder

    # API tests exercise the real fallback limiter without contacting Redis
    # from the developer's .env. Redis-backed behavior has dedicated tests.
    def unavailable_redis():
        raise RedisConnectionError("isolated API test: Redis unavailable")

    monkeypatch.setattr(_RedisClientHolder, "get", unavailable_redis)

    # Create app
    app = create_app()

    # Override database dependency to use test database
    async def override_get_db():
        yield db_session

    from app.api.deps import get_db

    app.dependency_overrides[get_db] = override_get_db

    from app.services.chat.coordination import SessionCoordinator, get_session_coordinator

    maker = async_sessionmaker(db_session.bind, expire_on_commit=False)
    coordinator = SessionCoordinator(maker)
    app.dependency_overrides[get_session_coordinator] = lambda: coordinator
    from app.api.v1.sessions import get_session_chat_service
    from app.services.chat.chat_service import ChatService

    app.dependency_overrides[get_session_chat_service] = lambda: ChatService(graph=None)

    # Create test client
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client

    # Clean up
    app.dependency_overrides.clear()


@pytest.fixture
async def test_token(app_client: AsyncClient) -> str:
    """
    Create a test authentication token.

    This fixture registers a user and returns their access token.
    """
    # Register a test user
    response = await app_client.post(
        "/api/v1/auth/register",
        json={
            "email": "test@example.com",
            "password": "TestPass123",
            "full_name": "Test User",
        },
    )

    # Login to get token
    response = await app_client.post(
        "/api/v1/auth/login",
        json={
            "email": "test@example.com",
            "password": "TestPass123",
        },
    )

    token = response.json()["access_token"]
    assert isinstance(token, str)
    return token


@pytest.fixture
def forbid_external_sockets(monkeypatch):
    """Explicitly opt isolated HTTP fixtures out of developer service URLs."""
    import socket

    from redis.exceptions import ConnectionError as RedisConnectionError

    from app.middleware.rate_limiter_redis import _RedisClientHolder

    attempts = []

    def reject(*args, **kwargs):
        attempts.append(True)
        raise AssertionError("Isolated HTTP test attempted external network access")

    def local_redis_outage():
        raise RedisConnectionError("Isolated HTTP test: no Redis transport")

    monkeypatch.setattr(_RedisClientHolder, "get", local_redis_outage)
    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setattr(socket.socket, "connect_ex", reject)
    monkeypatch.setattr(socket, "getaddrinfo", reject)
    yield
    assert attempts == []
