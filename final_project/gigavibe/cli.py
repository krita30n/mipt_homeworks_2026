from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from .attachments import AttachmentError, inject_file_contents
from .chat import ChatHistory
from .chunk_mode import ChunkModeCommand, parse_chunk_command, run_chunk_mode
from .config import ConfigError, load_app_config
from .errors import LLMClientError
from .models import AppConfig, ChatMessage
from .ollama_models import OllamaModelError, OllamaModelManager

InputFn = Callable[[str], str]
OutputFn = Callable[..., None]
ClearFn = Callable[[], None]
ClientFactory = Callable[[AppConfig], 'ChatClientProtocol']
ModelManagerFactory = Callable[[AppConfig], 'ModelManagerProtocol']

_PROMPT = '>>> '
_EXIT_COMMAND = '\\q'
_RESET_COMMAND = '/reset'


class ChatClientProtocol(Protocol):
    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        stream: bool,
        on_token: Callable[[str], None] | None,
    ) -> str: ...


class ModelManagerProtocol(Protocol):
    def has_model(self, model: str) -> bool: ...

    def pull_model(
        self,
        model: str,
        on_progress: Callable[[str], None] | None = None,
    ) -> None: ...


def run_cli(
    config_path: Path | None = None,
    *,
    input_fn: InputFn | None = None,
    output_fn: OutputFn | None = None,
    client_factory: ClientFactory | None = None,
    model_manager_factory: ModelManagerFactory | None = None,
    clear_fn: ClearFn | None = None,
) -> int:
    read_input = input if input_fn is None else input_fn
    write_output = print if output_fn is None else output_fn
    create_client = OpenAICompatibleClient if client_factory is None else client_factory
    create_model_manager = (
        _default_model_manager_factory if model_manager_factory is None else model_manager_factory
    )
    clear_screen_fn = clear_screen if clear_fn is None else clear_fn

    try:
        config = load_app_config(config_path=config_path)
    except ConfigError as exc:
        write_output(f'Ошибка конфигурации: {exc}')
        return 1

    model_ready = _prepare_model_if_needed(
        config=config,
        input_fn=read_input,
        output_fn=write_output,
        model_manager_factory=create_model_manager,
    )
    if model_ready is not None:
        return model_ready

    history = ChatHistory(limit_message=config.limit_message, limit_chars=config.limit_chars)
    try:
        client = create_client(config)
    except ModuleNotFoundError as exc:
        if exc.name == 'openai':
            write_output(
                'Не найден пакет openai в текущем интерпретаторе. '
                'Запустите через .venv: ./.venv/bin/python -m final_project.gigavibe.main'
            )
            return 1
        raise

    write_output('GigaVibeMiptCode готов к работе. Команды: \\q, /reset, /file_chunk.')
    while True:
        user_input = read_input(_PROMPT)
        command = user_input.strip()

        should_exit = _process_session_commands(
            command=command,
            history=history,
            output_fn=write_output,
            clear_fn=clear_screen_fn,
        )
        if should_exit is not None:
            if should_exit:
                return 0
            continue

        chunk_command, has_chunk_parse_error = _parse_chunk_command_or_report(
            command=command,
            output_fn=write_output,
        )
        if has_chunk_parse_error:
            continue
        if chunk_command is not None:
            run_chunk_mode(
                command=chunk_command,
                client=client,
                input_fn=read_input,
                output_fn=lambda text: write_output(text),
            )
            continue

        if command == '':
            continue

        _process_chat_turn(
            raw_input=user_input,
            history=history,
            client=client,
            system_prompt=config.system_prompt,
            output_fn=write_output,
        )


def clear_screen() -> None:
    command = 'cls' if os.name == 'nt' else 'clear'
    _ = os.system(command)


def _default_model_manager_factory(config: AppConfig) -> ModelManagerProtocol:
    if config.ollama_host is None:
        raise OllamaModelError('Не задан ollama_host для проверки модели Ollama.')
    return OllamaModelManager(
        host=config.ollama_host,
        timeout=config.model_check_timeout,
        pull_timeout=config.model_pull_timeout,
    )


def OpenAICompatibleClient(config: AppConfig) -> ChatClientProtocol:
    from .llm_client import OpenAICompatibleClient as _OpenAICompatibleClient

    return _OpenAICompatibleClient(config)


def _prepare_model_if_needed(
    *,
    config: AppConfig,
    input_fn: InputFn,
    output_fn: OutputFn,
    model_manager_factory: ModelManagerFactory,
) -> int | None:
    if config.provider != 'ollama' or not config.auto_pull_model:
        return None

    try:
        model_manager = model_manager_factory(config)
        if model_manager.has_model(config.model):
            return None

        output_fn('Выбранная модель не установлена, установить? y/n', end=' ')
        answer = input_fn('').strip().lower()
        if answer != 'y':
            output_fn('Выход из программы.')
            return 0

        output_fn(f'Начинаю скачивание модели {config.model} в Ollama...')
        model_manager.pull_model(
            config.model,
            on_progress=lambda message: output_fn(f'Ollama: {message}'),
        )
        output_fn('Модель установлена.')
    except OllamaModelError as exc:
        output_fn(f'Ошибка подготовки модели Ollama: {exc}')
        return 1

    return None


def _process_session_commands(
    *,
    command: str,
    history: ChatHistory,
    output_fn: OutputFn,
    clear_fn: ClearFn,
) -> bool | None:
    if command == _EXIT_COMMAND:
        output_fn('Выход из программы.')
        return True

    if command == _RESET_COMMAND:
        history.reset()
        clear_fn()
        output_fn('История чата очищена.')
        return False

    return None


def _parse_chunk_command_or_report(
    *,
    command: str,
    output_fn: OutputFn,
) -> tuple[ChunkModeCommand | None, bool]:
    try:
        return parse_chunk_command(command), False
    except ValueError as exc:
        output_fn(f'Некорректная команда /file_chunk: {exc}')
        return None, True


def _process_chat_turn(
    *,
    raw_input: str,
    history: ChatHistory,
    client: ChatClientProtocol,
    system_prompt: str | None,
    output_fn: OutputFn,
) -> None:
    try:
        processed = inject_file_contents(raw_input)
    except AttachmentError as exc:
        output_fn(f'Ошибка обработки файла: {exc}')
        return

    history.add_user_message(processed)
    context = history.build_context(system_prompt)

    try:
        output_fn('assistant> ', end='', flush=True)
        answer = client.generate(
            context,
            stream=True,
            on_token=lambda token: output_fn(token, end='', flush=True),
        )
        output_fn()
    except KeyboardInterrupt:
        history.remove_last_user_message()
        output_fn('\nЗапрос прерван пользователем.')
        return
    except LLMClientError as exc:
        history.remove_last_user_message()
        output_fn(f'Ошибка LLM: {exc}')
        return

    history.add_assistant_message(answer)
