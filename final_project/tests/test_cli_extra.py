from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import pytest

import final_project.gigavibe.cli as cli_module
from final_project.gigavibe.attachments import AttachmentError
from final_project.gigavibe.config import ConfigError
from final_project.gigavibe.llm_client import LLMClientError
from final_project.gigavibe.ollama_models import OllamaModelError


def _write_config(path: Path) -> None:
    path.write_text(
        '\n'.join(
            [
                'api_host: http://localhost:11434/v1/',
                'api_key: key',
                'model: test-model',
                'provider: openai_compatible',
            ]
        ),
        encoding='utf-8',
    )


class ErrorClient:
    def generate(self, *_args: object, **_kwargs: object) -> str:
        raise LLMClientError('network')


class FakeModelManager:
    def __init__(self, *, has_model: bool, error: OllamaModelError | None = None) -> None:
        self._has_model = has_model
        self._error = error
        self.pull_calls: list[str] = []

    def has_model(self, _model: str) -> bool:
        if self._error is not None:
            raise self._error
        return self._has_model

    def pull_model(
        self,
        model: str,
        on_progress: Callable[[str], None] | None = None,
    ) -> None:
        self.pull_calls.append(model)
        if on_progress is not None:
            on_progress('pulling manifest')
            on_progress('pulling layer: 512.0 B / 1.0 KB (50.0%)')


def test_cli_returns_one_on_config_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        cli_module,
        'load_app_config',
        lambda config_path: (_ for _ in ()).throw(ConfigError('bad config')),
    )

    exit_code = cli_module.run_cli(config_path=Path('/tmp/not-used.yaml'))

    assert exit_code == 1
    assert 'Ошибка конфигурации: bad config' in capsys.readouterr().out


def test_cli_returns_one_when_openai_package_missing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / 'config.yaml'
    _write_config(config_path)

    def missing_openai_client(_config: object) -> ErrorClient:
        error = ModuleNotFoundError("No module named 'openai'")
        error.name = 'openai'
        raise error

    exit_code = cli_module.run_cli(
        config_path=config_path,
        input_fn=_constant_input('\\q'),
        client_factory=missing_openai_client,
    )

    assert exit_code == 1
    assert 'Не найден пакет openai' in capsys.readouterr().out


def test_cli_handles_invalid_chunk_command(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / 'config.yaml'
    _write_config(config_path)

    monkeypatch.setattr(cli_module, 'OpenAICompatibleClient', lambda _config: ErrorClient())

    inputs = iter(['/file_chunk bad=1', '\\q'])
    monkeypatch.setattr('builtins.input', lambda _prompt='': next(inputs))

    exit_code = cli_module.run_cli(config_path=config_path)

    assert exit_code == 0
    assert 'Некорректная команда /file_chunk:' in capsys.readouterr().out


def test_cli_calls_chunk_mode_when_command_is_valid(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config_path = tmp_path / 'config.yaml'
    _write_config(config_path)
    called: list[str] = []

    monkeypatch.setattr(cli_module, 'OpenAICompatibleClient', lambda _config: ErrorClient())
    monkeypatch.setattr(
        cli_module,
        'run_chunk_mode',
        lambda **_kwargs: called.append('ok'),
    )

    inputs = iter(['/filechunk -y', '\\q'])
    monkeypatch.setattr('builtins.input', lambda _prompt='': next(inputs))

    exit_code = cli_module.run_cli(config_path=config_path)

    assert exit_code == 0
    assert called == ['ok']


def test_cli_empty_input_is_ignored(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config_path = tmp_path / 'config.yaml'
    _write_config(config_path)

    class NeverCalledClient:
        def __init__(self) -> None:
            self.called = False

        def generate(self, *_args: object, **_kwargs: object) -> str:
            self.called = True
            return 'x'

    client = NeverCalledClient()
    monkeypatch.setattr(cli_module, 'OpenAICompatibleClient', lambda _config: client)

    inputs = iter(['', '\\q'])
    monkeypatch.setattr('builtins.input', lambda _prompt='': next(inputs))

    exit_code = cli_module.run_cli(config_path=config_path)

    assert exit_code == 0
    assert client.called is False


def test_cli_attachment_error_is_handled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / 'config.yaml'
    _write_config(config_path)

    monkeypatch.setattr(cli_module, 'OpenAICompatibleClient', lambda _config: ErrorClient())
    monkeypatch.setattr(
        cli_module,
        'inject_file_contents',
        lambda _text: (_ for _ in ()).throw(AttachmentError('bad file')),
    )

    inputs = iter(['hello', '\\q'])
    monkeypatch.setattr('builtins.input', lambda _prompt='': next(inputs))

    exit_code = cli_module.run_cli(config_path=config_path)

    assert exit_code == 0
    assert 'Ошибка обработки файла: bad file' in capsys.readouterr().out


def test_cli_llm_error_is_handled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / 'config.yaml'
    _write_config(config_path)

    monkeypatch.setattr(cli_module, 'OpenAICompatibleClient', lambda _config: ErrorClient())

    inputs = iter(['hello', '\\q'])
    monkeypatch.setattr('builtins.input', lambda _prompt='': next(inputs))

    exit_code = cli_module.run_cli(config_path=config_path)

    assert exit_code == 0
    assert 'Ошибка LLM: network' in capsys.readouterr().out


def test_clear_screen_uses_platform_specific_command(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[str] = []

    def fake_system(command: str) -> int:
        called.append(command)
        return 0

    monkeypatch.setattr('final_project.gigavibe.cli.os.system', fake_system)
    monkeypatch.setattr('final_project.gigavibe.cli.os.name', 'nt')
    cli_module.clear_screen()

    monkeypatch.setattr('final_project.gigavibe.cli.os.name', 'posix')
    cli_module.clear_screen()

    assert called == ['cls', 'clear']


def test_cli_skips_ollama_pull_when_model_exists(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / 'config.yaml'
    _write_ollama_config(config_path)
    manager = FakeModelManager(has_model=True)

    exit_code = cli_module.run_cli(
        config_path=config_path,
        input_fn=_constant_input('\\q'),
        client_factory=lambda _config: ErrorClient(),
        model_manager_factory=lambda _config: manager,
    )

    assert exit_code == 0
    assert manager.pull_calls == []
    assert 'Выбранная модель не установлена' not in capsys.readouterr().out


def test_cli_exits_when_user_declines_missing_ollama_model(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / 'config.yaml'
    _write_ollama_config(config_path)
    manager = FakeModelManager(has_model=False)
    client_created: list[str] = []

    exit_code = cli_module.run_cli(
        config_path=config_path,
        input_fn=_constant_input('n'),
        client_factory=_recording_error_client_factory(client_created),
        model_manager_factory=lambda _config: manager,
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert 'Выбранная модель не установлена, установить? y/n' in out
    assert 'Выход из программы.' in out
    assert manager.pull_calls == []
    assert client_created == []


def test_cli_pulls_missing_ollama_model_when_user_accepts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / 'config.yaml'
    _write_ollama_config(config_path)
    manager = FakeModelManager(has_model=False)
    inputs = iter(['y', '\\q'])

    exit_code = cli_module.run_cli(
        config_path=config_path,
        input_fn=_iterator_input(inputs),
        client_factory=lambda _config: ErrorClient(),
        model_manager_factory=lambda _config: manager,
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert 'Начинаю скачивание модели test-model в Ollama...' in out
    assert 'Ollama: pulling manifest' in out
    assert 'Ollama: pulling layer: 512.0 B / 1.0 KB (50.0%)' in out
    assert 'Модель установлена.' in out
    assert manager.pull_calls == ['test-model']


def test_cli_returns_one_on_ollama_model_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / 'config.yaml'
    _write_ollama_config(config_path)
    manager = FakeModelManager(has_model=False, error=OllamaModelError('api down'))

    exit_code = cli_module.run_cli(
        config_path=config_path,
        input_fn=_constant_input('y'),
        client_factory=lambda _config: ErrorClient(),
        model_manager_factory=lambda _config: manager,
    )

    assert exit_code == 1
    assert 'Ошибка подготовки модели Ollama: api down' in capsys.readouterr().out


def _write_ollama_config(path: Path) -> None:
    path.write_text(
        '\n'.join(
            [
                'api_host: http://localhost:11434/v1/',
                'api_key: key',
                'model: test-model',
                'provider: ollama',
                'auto_pull_model: true',
            ]
        ),
        encoding='utf-8',
    )


def _constant_input(value: str) -> Callable[[str], str]:
    def read_input(_prompt: str = '') -> str:
        return value

    return read_input


def _iterator_input(values: Iterable[str]) -> Callable[[str], str]:
    iterator = iter(values)

    def read_input(_prompt: str = '') -> str:
        return next(iterator)

    return read_input


def _recording_error_client_factory(created: list[str]) -> Callable[[object], ErrorClient]:
    def create_client(_config: object) -> ErrorClient:
        created.append('created')
        return ErrorClient()

    return create_client
