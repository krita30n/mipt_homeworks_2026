from __future__ import annotations

from collections.abc import Callable, Sequence
import pathlib

import pytest

from final_project.gigavibe.chunk_mode import (
    ChunkModeCommand,
    parse_chunk_command,
    run_chunk_mode,
    split_text_into_chunks,
)
from final_project.gigavibe.models import ChatMessage


class StubChunkClient:
    def __init__(self) -> None:
        self.calls: list[list[ChatMessage]] = []

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        stream: bool,
        on_token: Callable[[str], None] | None,
    ) -> str:
        self.calls.append(list(messages))
        if on_token is not None:
            on_token('ok')
        return 'ok'


def test_parse_chunk_command_default() -> None:
    parsed = parse_chunk_command('/file_chunk')

    assert parsed == ChunkModeCommand(mode='paragraph', value=1, auto_yes=False)


def test_parse_chunk_command_alias_with_len_and_auto_yes() -> None:
    parsed = parse_chunk_command('/filechunk len=150 -y')

    assert parsed == ChunkModeCommand(mode='length', value=150, auto_yes=True)


def test_parse_chunk_command_invalid_param() -> None:
    with pytest.raises(ValueError, match='Неизвестный параметр'):
        _ = parse_chunk_command('/file_chunk bad=1')


def test_split_text_into_chunks_by_paragraphs() -> None:
    command = ChunkModeCommand(mode='paragraph', value=2, auto_yes=False)
    chunks = split_text_into_chunks('p1\n\n p2\np3\n', command)

    assert chunks == ['p1\n p2', 'p3']


def test_split_text_into_chunks_by_length() -> None:
    command = ChunkModeCommand(mode='length', value=3, auto_yes=False)
    chunks = split_text_into_chunks('abcdefg', command)

    assert chunks == ['abc', 'def', 'g']


def test_run_chunk_mode_auto_yes(tmp_path: pathlib.Path) -> None:
    file_path = tmp_path / 'text.txt'
    file_path.write_text('p1\np2', encoding='utf-8')
    command = ChunkModeCommand(mode='paragraph', value=1, auto_yes=True)
    client = StubChunkClient()

    inputs = iter([str(file_path), 'summarize'])
    outputs: list[str] = []

    def input_fn(_prompt: str) -> str:
        return next(inputs)

    run_chunk_mode(
        command=command,
        client=client,
        input_fn=input_fn,
        output_fn=outputs.append,
    )

    assert any('Обработка файла завершена.' in line for line in outputs)
    assert len(client.calls) == 2
