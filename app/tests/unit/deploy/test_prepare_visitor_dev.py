"""The local visitor stack receives only its explicitly allowed model settings."""

import stat

import pytest
import yaml
from dotenv import dotenv_values

from scripts import prepare_visitor_dev


def test_default_compose_and_templates_do_not_register_anthropic():
    for name in (".env.example", ".env.production.example", "docker-compose.yml"):
        template = (prepare_visitor_dev.ROOT / name).read_text(encoding="utf-8")
        assert "ANTHROPIC_API_KEY" not in template
        assert "ANTHROPIC_MODEL" not in template


def test_compose_passes_through_signing_key_without_a_shared_default():
    compose = yaml.safe_load((prepare_visitor_dev.ROOT / "docker-compose.yml").read_text())
    assert compose["services"]["api"]["environment"]["SECRET_KEY"] is None


def test_old_environment_does_not_reactivate_anthropic(monkeypatch):
    from app.config.settings import Settings

    field = "ANTHROPIC_API_KEY"
    for suffix in ("", "-here"):
        legacy = "-".join(("sk", "ant", "your", field.lower().replace("_", "-"))) + suffix
        monkeypatch.setenv(field, legacy)
        assert Settings(_env_file=None).ANTHROPIC_API_KEY is None
        config: dict[str, str | None] = {
            field: legacy,
            "ANTHROPIC_MODEL": "old",
            "GLM_MODEL": "primary",
        }
        assert prepare_visitor_dev.model_settings(config) == {"GLM_MODEL": "primary"}

    monkeypatch.setenv(field, "explicit-test-value")
    assert Settings(_env_file=None).ANTHROPIC_API_KEY == "explicit-test-value"


def test_private_model_config_uses_only_allowlisted_values(tmp_path, monkeypatch, capsys):
    source_root = tmp_path / "project"
    source_root.mkdir()
    (source_root / ".env").write_text(
        "OPENAI_API_KEY='fake-test-model-key'\n"
        "OPENAI_MODEL='fake-model'\n"
        "DATABASE_URL='fake-database-secret'\n"
        "UNRELATED_KEY='fake-unrelated-secret'\n",
        encoding="utf-8",
    )
    output = tmp_path / "model.env"
    output.write_text("old contents", encoding="utf-8")
    output.chmod(0o644)
    monkeypatch.setattr(prepare_visitor_dev, "ROOT", source_root)
    monkeypatch.setattr(prepare_visitor_dev, "DESTINATION", output)

    prepare_visitor_dev.main()

    assert dotenv_values(output) == {
        "OPENAI_API_KEY": "fake-test-model-key",
        "OPENAI_MODEL": "fake-model",
    }
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    captured = capsys.readouterr()
    assert "Prepared private local model configuration." in captured.out
    assert "fake-" not in captured.out + captured.err


def test_missing_project_env_fails_without_creating_output(tmp_path, monkeypatch, capsys):
    output = tmp_path / "model.env"
    monkeypatch.setattr(prepare_visitor_dev, "ROOT", tmp_path)
    monkeypatch.setattr(prepare_visitor_dev, "DESTINATION", output)

    with pytest.raises(SystemExit, match=r"Project \.env is missing"):
        prepare_visitor_dev.main()

    assert not output.exists()
    assert capsys.readouterr().out == ""
