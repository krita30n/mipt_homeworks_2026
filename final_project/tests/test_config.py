from __future__ import annotations

from pathlib import Path

import pytest

from final_project.gigavibe.config import ConfigError, load_app_config


def test_load_config_from_yaml(tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(
        '\n'.join(
            [
                'api_host: http://localhost:11434/v1/',
                'api_key: key',
                'model: gemma3:270m',
                'limit_message: 10',
                'limit_chars: 1000',
                'temperature: 0.4',
                'system_prompt: test-prompt',
                'provider: ollama',
                'auto_pull_model: false',
                'ollama_host: http://localhost:11434',
                'model_check_timeout: 3',
                'model_pull_timeout: 120',
            ]
        ),
        encoding='utf-8',
    )

    config = load_app_config(config_path=config_path)

    assert config.api_host == 'http://localhost:11434/v1/'
    assert config.api_key == 'key'
    assert config.model == 'gemma3:270m'
    assert config.limit_message == 10
    assert config.limit_chars == 1000
    assert config.temperature == 0.4
    assert config.system_prompt == 'test-prompt'
    assert config.provider == 'ollama'
    assert config.auto_pull_model is False
    assert config.ollama_host == 'http://localhost:11434'
    assert config.model_check_timeout == 3.0
    assert config.model_pull_timeout == 120.0


def test_env_overrides_yaml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(
        '\n'.join(
            [
                'api_host: http://localhost:11434/v1/',
                'api_key: yaml-key',
                'model: yaml-model',
                'limit_chars: 1000',
                'provider: ollama',
            ]
        ),
        encoding='utf-8',
    )
    monkeypatch.setenv('API_KEY', 'env-key')
    monkeypatch.setenv('MODEL', 'env-model')
    monkeypatch.setenv('LIMIT_CHARS', '2000')
    monkeypatch.setenv('PROVIDER', 'openai_compatible')
    monkeypatch.setenv('AUTO_PULL_MODEL', 'true')

    config = load_app_config(config_path=config_path)

    assert config.api_key == 'env-key'
    assert config.model == 'env-model'
    assert config.limit_chars == 2000
    assert config.provider == 'openai_compatible'
    assert config.auto_pull_model is True
    assert config.ollama_host is None


def test_env_only_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('API_HOST', 'http://localhost:11434/v1/')
    monkeypatch.setenv('API_KEY', 'env-key')
    monkeypatch.setenv('MODEL', 'gemma3:270m')
    monkeypatch.setenv('TEMPERATURE', '0.2')

    config = load_app_config()

    assert config.api_host == 'http://localhost:11434/v1/'
    assert config.provider == 'ollama'
    assert config.auto_pull_model is True
    assert config.ollama_host == 'http://localhost:11434'
    assert config.temperature == 0.2
    assert config.model_pull_timeout == 3600.0


def test_missing_config_file() -> None:
    with pytest.raises(ConfigError, match='Файл конфигурации не найден'):
        _ = load_app_config(config_path=Path('not_exists.yaml'))


def test_missing_required_values_in_yaml(tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text('api_host: http://localhost:11434/v1/\n', encoding='utf-8')

    with pytest.raises(ConfigError, match='api_key'):
        _ = load_app_config(config_path=config_path)


def test_temperature_validation(tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(
        '\n'.join(
            [
                'api_host: http://localhost:11434/v1/',
                'api_key: key',
                'model: model',
                'temperature: 1.2',
            ]
        ),
        encoding='utf-8',
    )

    with pytest.raises(ConfigError, match='temperature'):
        _ = load_app_config(config_path=config_path)
