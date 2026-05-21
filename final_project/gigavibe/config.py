from __future__ import annotations

import os
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse, urlunparse

from .models import AppConfig, Provider

_DEFAULT_TEMPERATURE = 0.7
_DEFAULT_MODEL_CHECK_TIMEOUT = 10.0
_DEFAULT_MODEL_PULL_TIMEOUT = 3600.0
_DEFAULT_CONFIG_CANDIDATES = (
    Path('final_project/config.yaml'),
    Path('config.yaml'),
)
_ENV_KEYS = {
    'api_host': 'API_HOST',
    'api_key': 'API_KEY',
    'model': 'MODEL',
    'limit_message': 'LIMIT_MESSAGE',
    'limit_chars': 'LIMIT_CHARS',
    'temperature': 'TEMPERATURE',
    'provider': 'PROVIDER',
    'auto_pull_model': 'AUTO_PULL_MODEL',
    'ollama_host': 'OLLAMA_HOST',
    'model_check_timeout': 'MODEL_CHECK_TIMEOUT',
    'model_pull_timeout': 'MODEL_PULL_TIMEOUT',
}
_CANONICAL_PROVIDERS: tuple[Provider, ...] = ('auto', 'ollama', 'openai_compatible')
_CANONICAL_PROVIDER_MAP: dict[str, Provider] = {
    'auto': 'auto',
    'ollama': 'ollama',
    'openai_compatible': 'openai_compatible',
}
_PROVIDER_ALIASES: dict[str, Provider] = {
    'lm_studio': 'openai_compatible',
    'llama_cpp': 'openai_compatible',
}
_TRUE_VALUES = {'1', 'true', 'yes', 'y', 'on'}
_FALSE_VALUES = {'0', 'false', 'no', 'n', 'off'}


class ConfigError(RuntimeError):
    pass


@dataclass(slots=True)
class _RawConfig:
    api_host: str | None
    api_key: str | None
    model: str | None
    limit_message: int | None
    limit_chars: int | None
    temperature: float
    system_prompt: str | None
    provider: Provider
    auto_pull_model: bool | None
    ollama_host: str | None
    model_check_timeout: float
    model_pull_timeout: float


def load_app_config(config_path: Path | None = None) -> AppConfig:
    config_data = _load_config_data(config_path, os.environ)
    merged_config_data = _merge_config_data(config_data, os.environ)
    raw = _build_raw_config(config_data=merged_config_data)

    api_host = _require_value(raw.api_host, 'api_host')
    api_key = _require_value(raw.api_key, 'api_key')
    model = _require_value(raw.model, 'model')
    provider = _resolve_provider(configured_provider=raw.provider, api_host=api_host)
    auto_pull_model = raw.auto_pull_model
    if auto_pull_model is None:
        auto_pull_model = provider == 'ollama'
    ollama_host = raw.ollama_host
    if ollama_host is None and provider == 'ollama':
        ollama_host = _infer_ollama_host(api_host)

    if not (0.0 <= raw.temperature <= 1.0):
        raise ConfigError('Параметр temperature должен быть в диапазоне [0, 1].')
    if raw.model_check_timeout <= 0:
        raise ConfigError('Параметр model_check_timeout должен быть > 0.')
    if raw.model_pull_timeout <= 0:
        raise ConfigError('Параметр model_pull_timeout должен быть > 0.')

    return AppConfig(
        api_host=api_host,
        api_key=api_key,
        model=model,
        limit_message=raw.limit_message,
        limit_chars=raw.limit_chars,
        temperature=raw.temperature,
        system_prompt=raw.system_prompt,
        provider=provider,
        auto_pull_model=auto_pull_model,
        ollama_host=ollama_host,
        model_check_timeout=raw.model_check_timeout,
        model_pull_timeout=raw.model_pull_timeout,
    )


def _load_config_data(config_path: Path | None, env_data: Mapping[str, str]) -> dict[str, object]:
    if config_path is not None:
        return _parse_config_file(config_path)

    env_has_required = _env_has_required_values(env_data)

    for candidate in _DEFAULT_CONFIG_CANDIDATES:
        if candidate.exists():
            try:
                return _parse_config_file(candidate)
            except ConfigError as exc:
                if env_has_required and 'PyYAML' in str(exc):
                    return {}
                raise

    return {}


def _env_has_required_values(env_data: Mapping[str, str]) -> bool:
    return all(env_data.get(key) not in {None, ''} for key in ['API_HOST', 'API_KEY', 'MODEL'])


def _parse_config_file(path: Path) -> dict[str, object]:
    if path.suffix.lower() != '.yaml':
        raise ConfigError('Поддерживается только YAML-конфиг с расширением .yaml.')

    if not path.exists():
        raise ConfigError(f'Файл конфигурации не найден: {path}')

    loaded = _load_yaml(path)

    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ConfigError(f'{path.name} должен содержать объект (mapping) верхнего уровня.')

    normalized: dict[str, object] = {}
    for key, value in loaded.items():
        normalized[str(key)] = value
    return normalized


def _load_yaml(path: Path) -> object:
    try:
        yaml_module: Any = import_module('yaml')
    except ModuleNotFoundError as exc:
        raise ConfigError('Для чтения config.yaml нужен пакет PyYAML.') from exc

    try:
        return yaml_module.safe_load(path.read_text(encoding='utf-8'))
    except yaml_module.YAMLError as exc:
        raise ConfigError(f'Не удалось прочитать YAML-конфиг: {exc}') from exc
    except OSError as exc:
        raise ConfigError(f'Не удалось открыть YAML-конфиг: {exc}') from exc


def _build_raw_config(config_data: Mapping[str, object]) -> _RawConfig:
    return _RawConfig(
        api_host=_pick_str('api_host', config_data),
        api_key=_pick_str('api_key', config_data),
        model=_pick_str('model', config_data),
        limit_message=_pick_optional_int('limit_message', config_data),
        limit_chars=_pick_optional_int('limit_chars', config_data),
        temperature=_pick_optional_float('temperature', config_data, default=_DEFAULT_TEMPERATURE),
        system_prompt=_pick_str('system_prompt', config_data),
        provider=_pick_provider(config_data),
        auto_pull_model=_pick_optional_bool('auto_pull_model', config_data),
        ollama_host=_pick_str('ollama_host', config_data),
        model_check_timeout=_pick_optional_float(
            'model_check_timeout',
            config_data,
            default=_DEFAULT_MODEL_CHECK_TIMEOUT,
        ),
        model_pull_timeout=_pick_optional_float(
            'model_pull_timeout',
            config_data,
            default=_DEFAULT_MODEL_PULL_TIMEOUT,
        ),
    )


def _require_value(value: str | None, key: str) -> str:
    if value is None or value == '':
        env_key = _ENV_KEYS[key]
        raise ConfigError(
            f'Параметр {key} обязателен в config.yaml или переменной окружения {env_key}.'
        )
    return value


def _pick_str(key: str, file_data: Mapping[str, object]) -> str | None:
    raw_value = file_data.get(key)
    if raw_value is None:
        return None
    return str(raw_value).strip()


def _pick_optional_int(key: str, file_data: Mapping[str, object]) -> int | None:
    raw_value = file_data.get(key)
    if raw_value is None:
        return None

    try:
        number = int(str(raw_value).strip())
    except ValueError as exc:
        raise ConfigError(f'Параметр {key} должен быть целым числом.') from exc

    if number <= 0:
        raise ConfigError(f'Параметр {key} должен быть > 0.')

    return number


def _pick_optional_float(
    key: str,
    file_data: Mapping[str, object],
    *,
    default: float,
) -> float:
    raw_value = file_data.get(key)
    if raw_value is None:
        return default

    try:
        return float(str(raw_value).strip())
    except ValueError as exc:
        raise ConfigError(f'Параметр {key} должен быть числом.') from exc


def _merge_config_data(
    file_data: Mapping[str, object],
    env_data: Mapping[str, str],
) -> dict[str, object]:
    merged = dict(file_data)
    for config_key, env_key in _ENV_KEYS.items():
        env_value = env_data.get(env_key)
        if env_value is not None:
            merged[config_key] = env_value
    return merged


def _pick_provider(file_data: Mapping[str, object]) -> Provider:
    raw_value = _pick_str('provider', file_data)
    if raw_value is None or raw_value == '':
        return 'auto'

    normalized_value = raw_value.lower()
    aliased_provider = _PROVIDER_ALIASES.get(normalized_value)
    if aliased_provider is not None:
        return aliased_provider

    canonical_provider = _CANONICAL_PROVIDER_MAP.get(normalized_value)
    if canonical_provider is not None:
        return canonical_provider

    allowed_canonical = ', '.join(_CANONICAL_PROVIDERS)
    allowed_legacy = ', '.join(sorted(_PROVIDER_ALIASES))
    raise ConfigError(
        'Параметр provider должен быть одним из: '
        f'{allowed_canonical}. '
        f'Legacy-алиасы: {allowed_legacy}.'
    )


def _pick_optional_bool(key: str, file_data: Mapping[str, object]) -> bool | None:
    raw_value = file_data.get(key)
    if raw_value is None:
        return None

    normalized = str(raw_value).strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False

    raise ConfigError(f'Параметр {key} должен быть bool: true/false.')


def _resolve_provider(*, configured_provider: Provider, api_host: str) -> Provider:
    if configured_provider != 'auto':
        return configured_provider

    parsed = urlparse(api_host)
    if parsed.port == 11434 or 'ollama' in parsed.netloc.lower():
        return 'ollama'
    return 'openai_compatible'


def _infer_ollama_host(api_host: str) -> str:
    parsed = urlparse(api_host)
    if not parsed.scheme or not parsed.netloc:
        return api_host.rstrip('/').removesuffix('/v1')

    return urlunparse((parsed.scheme, parsed.netloc, '', '', '', '')).rstrip('/')
