from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

import final_project.gigavibe.llm_client as llm_module
from final_project.gigavibe.llm_client import LLMClientError, OpenAICompatibleClient
from final_project.gigavibe.models import AppConfig, ChatMessage


class FakeCompletions:
    def __init__(self) -> None:
        self.should_fail = False

    def create(self, **kwargs: object) -> object:
        if self.should_fail:
            raise RuntimeError('boom')

        if bool(kwargs.get('stream')):
            return [
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content='he'))]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content='llo'))]),
            ]

        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='plain-response'))],
        )


class FakeOpenAI:
    def __init__(self, **_kwargs: object) -> None:
        self.chat = SimpleNamespace(completions=FakeCompletions())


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


def test_generate_non_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_module, 'OpenAI', FakeOpenAI)
    client = OpenAICompatibleClient(_config())

    result = client.generate([ChatMessage(role='user', content='hi')], stream=False, on_token=None)

    assert result == 'plain-response'


def test_generate_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_module, 'OpenAI', FakeOpenAI)
    client = OpenAICompatibleClient(_config())
    seen: list[str] = []

    result = client.generate(
        [ChatMessage(role='user', content='hi')],
        stream=True,
        on_token=seen.append,
    )

    assert result == 'hello'
    assert seen == ['he', 'llo']


def test_generate_wraps_api_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_module, 'OpenAI', FakeOpenAI)
    client = OpenAICompatibleClient(_config())
    fake_completions = cast(Any, client._client).chat.completions
    fake_completions.should_fail = True

    with pytest.raises(LLMClientError, match='Ошибка запроса к LLM'):
        _ = client.generate([ChatMessage(role='user', content='hi')], stream=False, on_token=None)
