from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Role = Literal['system', 'user', 'assistant']
Provider = Literal['auto', 'ollama', 'openai_compatible']


@dataclass(slots=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(slots=True)
class AppConfig:
    api_host: str
    api_key: str
    model: str
    limit_message: int | None
    limit_chars: int | None
    temperature: float
    system_prompt: str | None
    provider: Provider
    auto_pull_model: bool
    ollama_host: str | None
    model_check_timeout: float
    model_pull_timeout: float
