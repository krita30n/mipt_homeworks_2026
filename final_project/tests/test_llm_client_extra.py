from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

import final_project.gigavibe.llm_client as llm_module
from final_project.gigavibe.llm_client import OpenAICompatibleClient
from final_project.gigavibe.models import AppConfig, ChatMessage


class RichFakeCompletions:
    def __init__(self) -> None:
        self.raise_keyboard_interrupt = False
        self.non_stream_none_content = False

    def create(self, **kwargs: object) -> object:
        if self.raise_keyboard_interrupt:
            raise KeyboardInterrupt()

        if bool(kwargs.get('stream')):
            return [
                SimpleNamespace(choices=[]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=''))]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content='ok'))]),
            ]

        if self.non_stream_none_content:
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))])

        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='ready'))])


class RichFakeOpenAI:
    def __init__(self, **_kwargs: object) -> None:
        self.chat = SimpleNamespace(completions=RichFakeCompletions())


def _config() -> AppConfig:
    return AppConfig(
        api_host='http://localhost:11434/v1/',
        api_key='k',
        model='m',
        limit_message=None,
        limit_chars=None,
        temperature=0.3,
        system_prompt=None,
        provider='openai_compatible',
        auto_pull_model=False,
        ollama_host=None,
        model_check_timeout=10.0,
        model_pull_timeout=3600.0,
    )


def test_generate_re_raises_keyboard_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_module, 'OpenAI', RichFakeOpenAI)
    client = OpenAICompatibleClient(_config())
    fake_completions = cast(Any, client._client).chat.completions
    fake_completions.raise_keyboard_interrupt = True

    with pytest.raises(KeyboardInterrupt):
        _ = client.generate([ChatMessage(role='user', content='x')], stream=False, on_token=None)


def test_stream_ignores_empty_pieces(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_module, 'OpenAI', RichFakeOpenAI)
    client = OpenAICompatibleClient(_config())

    result = client.generate([ChatMessage(role='user', content='x')], stream=True, on_token=None)

    assert result == 'ok'


def test_non_stream_none_content_returns_empty_string(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_module, 'OpenAI', RichFakeOpenAI)
    client = OpenAICompatibleClient(_config())
    fake_completions = cast(Any, client._client).chat.completions
    fake_completions.non_stream_none_content = True

    result = client.generate([ChatMessage(role='user', content='x')], stream=False, on_token=None)

    assert result == ''
