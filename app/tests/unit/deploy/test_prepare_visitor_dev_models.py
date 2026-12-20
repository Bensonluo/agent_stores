"""The isolated dev environment keeps index and retrieval model choices aligned."""

from scripts.prepare_visitor_dev import model_settings


def test_glm_uses_its_query_model_instead_of_local_checkpoint():
    settings = model_settings(
        {
            "EMBEDDING_PROVIDER": "glm",
            "EMBEDDING_MODEL": "bge-m3",
            "DATABASE_URL": "should-not-be-copied",
        }
    )
    assert settings["EMBEDDING_MODEL"] == "embedding-2"
    assert "DATABASE_URL" not in settings


def test_openai_uses_its_dedicated_model_and_default():
    assert (
        model_settings(
            {
                "EMBEDDING_PROVIDER": "openai",
                "OPENAI_EMBEDDING_MODEL": "custom-model",
                "EMBEDDING_MODEL": "bge-m3",
            }
        )["EMBEDDING_MODEL"]
        == "custom-model"
    )
    assert (
        model_settings({"EMBEDDING_PROVIDER": "openai"})["EMBEDDING_MODEL"]
        == "text-embedding-3-small"
    )


def test_local_embedding_configuration_is_preserved():
    assert (
        model_settings({"EMBEDDING_PROVIDER": "local", "EMBEDDING_MODEL": "local-checkpoint"})[
            "EMBEDDING_MODEL"
        ]
        == "local-checkpoint"
    )
