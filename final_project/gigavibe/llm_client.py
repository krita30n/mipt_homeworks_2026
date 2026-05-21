from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

from openai import OpenAI

from .errors import LLMClientError
from .models import AppConfig, ChatMessage

MessagePayload = dict[str, str]
__all__ = ['LLMClientError', 'OpenAICompatibleClient']


class OpenAICompatibleClient:
    def __init__(self, config: AppConfig) -> None:
        self._client = OpenAI(api_key=config.api_key, base_url=config.api_host)
        self._model = config.model
        self._temperature = config.temperature

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        stream: bool,
        on_token: Callable[[str], None] | None,
    ) -> str:
        payload = _build_payload(messages)

        try:
            if stream:
                return self._generate_stream(payload=payload, on_token=on_token)
            return self._generate_simple(payload=payload)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            raise LLMClientError(f'Ошибка запроса к LLM: {exc}') from exc

    def _generate_simple(self, payload: list[MessagePayload]) -> str:
        response = cast(
            Any,
            self._client.chat.completions.create(
                model=self._model,
                messages=cast(Any, payload),
                temperature=self._temperature,
                stream=False,
            ),
        )
        content = response.choices[0].message.content
        return '' if content is None else content

    def _generate_stream(
        self,
        *,
        payload: list[MessagePayload],
        on_token: Callable[[str], None] | None,
    ) -> str:
        stream_response = cast(
            Any,
            self._client.chat.completions.create(
                model=self._model,
                messages=cast(Any, payload),
                temperature=self._temperature,
                stream=True,
            ),
        )

        parts: list[str] = []
        for chunk in stream_response:
            if not chunk.choices:
                continue
            piece = chunk.choices[0].delta.content
            if piece is None or piece == '':
                continue
            parts.append(piece)
            if on_token is not None:
                on_token(piece)

        return ''.join(parts)


def _build_payload(messages: Sequence[ChatMessage]) -> list[MessagePayload]:
    return [{'role': message.role, 'content': message.content} for message in messages]
