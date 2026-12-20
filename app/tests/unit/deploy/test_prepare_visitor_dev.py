"""The local visitor stack receives only its explicitly allowed model settings."""

import stat

import pytest
from dotenv import dotenv_values

from scripts import prepare_visitor_dev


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
