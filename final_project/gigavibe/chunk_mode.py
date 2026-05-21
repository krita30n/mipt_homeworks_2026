from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from .attachments import AttachmentError, read_text_file
from .errors import LLMClientError
from .models import ChatMessage

ChunkMode = Literal['paragraph', 'length']
_PROMPT = '>>> '
_CHUNK_COMMANDS = {'/file_chunk', '/filechunk'}


@dataclass(slots=True, frozen=True)
class ChunkModeCommand:
    mode: ChunkMode
    value: int
    auto_yes: bool


class ChunkClientProtocol(Protocol):
    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        stream: bool,
        on_token: Callable[[str], None] | None,
    ) -> str: ...


def parse_chunk_command(command: str) -> ChunkModeCommand | None:
    tokens = command.strip().split()
    if not tokens or tokens[0] not in _CHUNK_COMMANDS:
        return None

    mode: ChunkMode = 'paragraph'
    value = 1
    auto_yes = False
    mode_specified = False

    for token in tokens[1:]:
        if token == '-y':
            auto_yes = True
            continue

        if token.startswith('paragraph='):
            mode, value, mode_specified = _parse_mode_token(
                token=token,
                current_mode='paragraph',
                mode_name='paragraph',
                mode_specified=mode_specified,
            )
            continue

        if token.startswith('len='):
            mode, value, mode_specified = _parse_mode_token(
                token=token,
                current_mode='length',
                mode_name='len',
                mode_specified=mode_specified,
            )
            continue

        raise ValueError(f'Неизвестный параметр: {token}')

    return ChunkModeCommand(mode=mode, value=value, auto_yes=auto_yes)


def split_text_into_chunks(text: str, command: ChunkModeCommand) -> list[str]:
    if command.mode == 'length':
        return [text[index : index + command.value] for index in range(0, len(text), command.value)]

    paragraphs = [paragraph for paragraph in text.splitlines() if paragraph.strip() != '']
    if not paragraphs:
        return []

    step = command.value
    return [
        '\n'.join(paragraphs[index : index + step]) for index in range(0, len(paragraphs), step)
    ]


def run_chunk_mode(
    *,
    command: ChunkModeCommand,
    client: ChunkClientProtocol,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> None:
    output_fn('Введите путь до файла')
    path = Path(input_fn(_PROMPT).strip())

    try:
        text = read_text_file(path)
    except AttachmentError as exc:
        output_fn(f'Ошибка файла: {exc}')
        return

    output_fn('Принято. Что нужно сделать для каждого фрагмента (User Prompt)?')
    user_prompt = input_fn(_PROMPT).strip()
    if user_prompt == '':
        output_fn('Пустой prompt. Режим chunk отменён.')
        return

    chunks = split_text_into_chunks(text, command)
    if not chunks:
        output_fn('Файл пустой. Обработка не требуется.')
        return

    output_fn('Принято. Начинаю обработку:')
    for index, chunk in enumerate(chunks):
        if index > 0 and not command.auto_yes and not _wait_for_enter(input_fn, output_fn):
            output_fn('Обработка файла прервана пользователем.')
            return

        messages = [ChatMessage(role='user', content=f'{user_prompt}\n\n{chunk}')]
        try:
            answer = client.generate(messages, stream=False, on_token=None)
            output_fn(f'assistant> {answer}')
        except KeyboardInterrupt:
            output_fn('Запрос прерван пользователем. Переходим к следующему чанку.')
        except LLMClientError as exc:
            output_fn(f'Ошибка LLM: {exc}')

    output_fn('Обработка файла завершена.')


def _parse_positive_int(raw: str, name: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f'Параметр {name} должен быть целым числом.') from exc
    if value <= 0:
        raise ValueError(f'Параметр {name} должен быть > 0.')
    return value


def _parse_mode_token(
    *,
    token: str,
    current_mode: ChunkMode,
    mode_name: str,
    mode_specified: bool,
) -> tuple[ChunkMode, int, bool]:
    if mode_specified:
        raise ValueError('Укажите только один режим chunk-разбиения.')

    raw_value = token.split('=', maxsplit=1)[1]
    parsed_value = _parse_positive_int(raw_value, mode_name)
    return current_mode, parsed_value, True


def _wait_for_enter(
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> bool:
    while True:
        stripped = input_fn(_PROMPT).strip()
        if stripped == '':
            return True
        if stripped == '\\q':
            return False
        output_fn('Для перехода к следующему чанку нажмите Enter или используйте \\q для выхода.')
