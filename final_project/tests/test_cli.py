from __future__ import annotations

from pathlib import Path

import pytest

import final_project.gigavibe.cli as cli_module
from final_project.gigavibe.models import ChatMessage


class FakeClient:
    def __init__(self, responses: list[object]) -> None:
        self._responses = responses
        self.calls: list[list[ChatMessage]] = []

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        stream: bool,
        on_token: object,
    ) -> str:
        self.calls.append(messages.copy())
        response = self._responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        if stream and callable(on_token):
            for token in ['A', 'B']:
                on_token(token)
        return str(response)


class FakeClientFactory:
    def __init__(self, responses: list[object]) -> None:
        self.client = FakeClient(responses=responses)

    def __call__(self, _config: object) -> FakeClient:
        return self.client


def _write_config(path: Path) -> None:
    path.write_text(
        '\n'.join(
            [
                'api_host: http://localhost:11434/v1/',
                'api_key: key',
                'model: test-model',
                'provider: openai_compatible',
                'system_prompt: system',
            ]
        ),
        encoding='utf-8',
    )


def test_cli_basic_dialog(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / 'config.yaml'
    _write_config(config_path)
    factory = FakeClientFactory(responses=['done'])

    monkeypatch.setattr(cli_module, 'OpenAICompatibleClient', factory)
    monkeypatch.setattr(cli_module, 'clear_screen', lambda: None)

    inputs = iter(['hello', '\\q'])
    monkeypatch.setattr('builtins.input', lambda _prompt='': next(inputs))

    exit_code = cli_module.run_cli(config_path=config_path)

    assert exit_code == 0
    out = capsys.readouterr().out
    assert 'assistant> AB' in out
    assert 'Выход из программы.' in out
    assert len(factory.client.calls) == 1
    assert factory.client.calls[0][0].role == 'system'
    assert factory.client.calls[0][1].content == 'hello'


def test_cli_handles_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / 'config.yaml'
    _write_config(config_path)
    factory = FakeClientFactory(responses=[KeyboardInterrupt(), 'ok'])

    monkeypatch.setattr(cli_module, 'OpenAICompatibleClient', factory)
    monkeypatch.setattr(cli_module, 'clear_screen', lambda: None)

    inputs = iter(['first', 'second', '\\q'])
    monkeypatch.setattr('builtins.input', lambda _prompt='': next(inputs))

    exit_code = cli_module.run_cli(config_path=config_path)

    assert exit_code == 0
    out = capsys.readouterr().out
    assert 'Запрос прерван пользователем.' in out
    assert len(factory.client.calls) == 2
    assert factory.client.calls[1][-1].content == 'second'


def test_cli_reset_command(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / 'config.yaml'
    _write_config(config_path)
    factory = FakeClientFactory(responses=[])
    cleared: list[str] = []

    monkeypatch.setattr(cli_module, 'OpenAICompatibleClient', factory)
    monkeypatch.setattr(cli_module, 'clear_screen', lambda: cleared.append('x'))

    inputs = iter(['/reset', '\\q'])
    monkeypatch.setattr('builtins.input', lambda _prompt='': next(inputs))

    exit_code = cli_module.run_cli(config_path=config_path)

    assert exit_code == 0
    out = capsys.readouterr().out
    assert 'История чата очищена.' in out
    assert cleared == ['x']
