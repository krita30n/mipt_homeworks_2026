from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from .models import ChatMessage

MessageRole = Literal['user', 'assistant']


class ChatHistory:
    def __init__(
        self,
        *,
        limit_message: int | None,
        limit_chars: int | None,
    ) -> None:
        self._messages: list[ChatMessage] = []
        self._limit_message = limit_message
        self._limit_chars = limit_chars

    @property
    def messages(self) -> tuple[ChatMessage, ...]:
        return tuple(self._messages)

    def reset(self) -> None:
        self._messages.clear()

    def add_user_message(self, content: str) -> ChatMessage:
        return self._add_message(role='user', content=content)

    def add_assistant_message(self, content: str) -> ChatMessage:
        return self._add_message(role='assistant', content=content)

    def remove_last_user_message(self) -> None:
        if self._messages and self._messages[-1].role == 'user':
            self._messages.pop()

    def build_context(self, system_prompt: str | None) -> list[ChatMessage]:
        context = list(self._messages)
        if system_prompt:
            return [ChatMessage(role='system', content=system_prompt), *context]
        return context

    def context_chars(self) -> int:
        return _total_chars(self._messages)

    def _add_message(self, *, role: MessageRole, content: str) -> ChatMessage:
        message = ChatMessage(role=role, content=self._trim_message_if_needed(content))
        self._messages.append(message)
        self._enforce_limits()
        return message

    def _trim_message_if_needed(self, content: str) -> str:
        if self._limit_chars is None or len(content) <= self._limit_chars:
            return content
        return content[-self._limit_chars :]

    def _enforce_limits(self) -> None:
        if self._limit_message is not None:
            while len(self._messages) > self._limit_message:
                self._messages.pop(0)

        if self._limit_chars is not None:
            while self._messages and _total_chars(self._messages) > self._limit_chars:
                self._messages.pop(0)


def _total_chars(messages: Iterable[ChatMessage]) -> int:
    return sum(len(message.content) for message in messages)
