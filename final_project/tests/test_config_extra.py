from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest

from final_project.gigavibe.config import ConfigError, load_app_config


def test_empty_yaml_still_requires_required_fields(tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text('', encoding='utf-8')

    with pytest.raises(ConfigError, match='api_host'):
        _ = load_app_config(config_path=config_path)


def test_yaml_top_level_must_be_mapping(tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text('- just\n- list\n', encoding='utf-8')

    with pytest.raises(ConfigError, match='mapping'):
        _ = load_app_config(config_path=config_path)


def test_yaml_parse_error(tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text('api_host: [broken\n', encoding='utf-8')

    with pytest.raises(ConfigError, match='Не удалось прочитать YAML-конфиг'):
        _ = load_app_config(config_path=config_path)


def test_yaml_read_oserror(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text('api_host: x', encoding='utf-8')

    original_read_text = cast(Any, Path.read_text)

    def patched_read_text(self: Path, *args: object, **kwargs: object) -> str:
        if self == config_path:
            raise OSError('broken read')
        return cast(str, original_read_text(self, *args, **kwargs))

    monkeypatch.setattr(Path, 'read_text', patched_read_text)

    with pytest.raises(ConfigError, match='Не удалось открыть YAML-конфиг'):
        _ = load_app_config(config_path=config_path)


def test_limit_message_must_be_positive_int(tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(
        '\n'.join(
            [
                'api_host: host',
                'api_key: key',
                'model: model',
                'limit_message: zero',
            ]
        ),
        encoding='utf-8',
    )

    with pytest.raises(ConfigError, match='limit_message должен быть целым числом'):
        _ = load_app_config(config_path=config_path)


def test_limit_chars_must_be_positive(tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(
        '\n'.join(
            [
                'api_host: host',
                'api_key: key',
                'model: model',
                'limit_chars: 0',
            ]
        ),
        encoding='utf-8',
    )

    with pytest.raises(ConfigError, match='limit_chars должен быть > 0'):
        _ = load_app_config(config_path=config_path)


def test_temperature_default_is_used(tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(
        '\n'.join(
            [
                'api_host: host',
                'api_key: key',
                'model: model',
            ]
        ),
        encoding='utf-8',
    )

    config = load_app_config(config_path=config_path)

    assert config.temperature == 0.7


def test_temperature_must_be_float(tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(
        '\n'.join(
            [
                'api_host: host',
                'api_key: key',
                'model: model',
                'temperature: nope',
            ]
        ),
        encoding='utf-8',
    )

    with pytest.raises(ConfigError, match='temperature должен быть числом'):
        _ = load_app_config(config_path=config_path)


def test_only_yaml_extension_supported(tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yml'
    config_path.write_text('api_host: x', encoding='utf-8')

    with pytest.raises(ConfigError, match='только YAML-конфиг'):
        _ = load_app_config(config_path=config_path)


def test_provider_must_be_known(tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(
        '\n'.join(
            [
                'api_host: host',
                'api_key: key',
                'model: model',
                'provider: custom',
            ]
        ),
        encoding='utf-8',
    )

    with pytest.raises(ConfigError, match='provider'):
        _ = load_app_config(config_path=config_path)


@pytest.mark.parametrize('legacy_provider', ['lm_studio', 'llama_cpp'])
def test_legacy_provider_in_yaml_is_normalized_to_openai_compatible(
    legacy_provider: str,
    tmp_path: Path,
) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(
        '\n'.join(
            [
                'api_host: host',
                'api_key: key',
                'model: model',
                f'provider: {legacy_provider}',
            ]
        ),
        encoding='utf-8',
    )

    config = load_app_config(config_path=config_path)

    assert config.provider == 'openai_compatible'


def test_auto_pull_model_must_be_bool(tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(
        '\n'.join(
            [
                'api_host: host',
                'api_key: key',
                'model: model',
                'auto_pull_model: maybe',
            ]
        ),
        encoding='utf-8',
    )

    with pytest.raises(ConfigError, match='auto_pull_model'):
        _ = load_app_config(config_path=config_path)


def test_model_check_timeout_must_be_positive(tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(
        '\n'.join(
            [
                'api_host: host',
                'api_key: key',
                'model: model',
                'model_check_timeout: 0',
            ]
        ),
        encoding='utf-8',
    )

    with pytest.raises(ConfigError, match='model_check_timeout должен быть > 0'):
        _ = load_app_config(config_path=config_path)


def test_model_pull_timeout_must_be_positive(tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(
        '\n'.join(
            [
                'api_host: host',
                'api_key: key',
                'model: model',
                'model_pull_timeout: 0',
            ]
        ),
        encoding='utf-8',
    )

    with pytest.raises(ConfigError, match='model_pull_timeout должен быть > 0'):
        _ = load_app_config(config_path=config_path)


def test_system_prompt_is_loaded_only_from_yaml(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(
        '\n'.join(
            [
                'api_host: host',
                'api_key: key',
                'model: model',
                'system_prompt: yaml-prompt',
            ]
        ),
        encoding='utf-8',
    )
    monkeypatch.setenv('SYSTEM_PROMPT', 'env-prompt')

    config = load_app_config(config_path=config_path)

    assert config.system_prompt == 'yaml-prompt'


@pytest.mark.parametrize('legacy_provider', ['lm_studio', 'llama_cpp'])
def test_legacy_provider_in_env_is_normalized_to_openai_compatible(
    legacy_provider: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(
        '\n'.join(
            [
                'api_host: host',
                'api_key: key',
                'model: model',
            ]
        ),
        encoding='utf-8',
    )
    monkeypatch.setenv('PROVIDER', legacy_provider)

    config = load_app_config(config_path=config_path)

    assert config.provider == 'openai_compatible'


def test_uses_env_when_yaml_exists_but_pyyaml_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'config.yaml').write_text('api_host: from-yaml', encoding='utf-8')
    monkeypatch.setenv('API_HOST', 'http://localhost:11434/v1/')
    monkeypatch.setenv('API_KEY', 'env-key')
    monkeypatch.setenv('MODEL', 'env-model')

    import final_project.gigavibe.config as config_module

    def missing_yaml(_name: str) -> object:
        raise ModuleNotFoundError("No module named 'yaml'")

    monkeypatch.setattr(config_module, 'import_module', missing_yaml)
    config = load_app_config()

    assert config.api_host == 'http://localhost:11434/v1/'
    assert config.api_key == 'env-key'
    assert config.model == 'env-model'
