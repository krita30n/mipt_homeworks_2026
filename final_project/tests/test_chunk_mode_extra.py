from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from final_project.gigavibe.chunk_mode import ChunkModeCommand, parse_chunk_command, run_chunk_mode
from final_project.gigavibe.llm_client import LLMClientError
from final_project.gigavibe.models import ChatMessage


class SequencedChunkClient:
    def __init__(self, responses: list[object]) -> None:
        self._responses = responses
        self.calls: list[list[ChatMessage]] = []

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        stream: bool,
        on_token: Callable[[str], None] | None,
    ) -> str:
        self.calls.append(list(messages))
        response = self._responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return str(response)


def _iter_input(values: list[str]) -> Callable[[str], str]:
    iterator = iter(values)

    def input_fn(_prompt: str) -> str:
        return next(iterator)

    return input_fn


def test_parse_chunk_command_empty_and_non_command() -> None:
    assert parse_chunk_command('   ') is None
    assert parse_chunk_command('/help') is None


def test_parse_chunk_command_rejects_two_modes() -> None:
    with pytest.raises(ValueError, match='только один режим'):
        _ = parse_chunk_command('/file_chunk paragraph=2 len=10')


def test_parse_chunk_command_invalid_numbers() -> None:
    with pytest.raises(ValueError, match='должен быть целым числом'):
        _ = parse_chunk_command('/file_chunk len=abc')

    with pytest.raises(ValueError, match='должен быть > 0'):
        _ = parse_chunk_command('/file_chunk paragraph=0')


def test_run_chunk_mode_file_error_outputs_message(capsys: pytest.CaptureFixture[str]) -> None:
    command = ChunkModeCommand(mode='paragraph', value=1, auto_yes=True)
    client = SequencedChunkClient(responses=[])
    run_chunk_mode(
        command=command,
        client=client,
        input_fn=_iter_input(['/tmp/not-exists-file.txt']),
        output_fn=print,
    )

    out = capsys.readouterr().out
    assert 'Ошибка файла:' in out


def test_run_chunk_mode_empty_prompt_stops(tmp_path: Path) -> None:
    file_path = tmp_path / 'text.txt'
    file_path.write_text('line', encoding='utf-8')

    command = ChunkModeCommand(mode='paragraph', value=1, auto_yes=True)
    client = SequencedChunkClient(responses=[])
    outputs: list[str] = []
    run_chunk_mode(
        command=command,
        client=client,
        input_fn=_iter_input([str(file_path), '']),
        output_fn=outputs.append,
    )

    assert outputs[-1] == 'Пустой prompt. Режим chunk отменён.'
    assert client.calls == []


def test_run_chunk_mode_empty_file_stops(tmp_path: Path) -> None:
    file_path = tmp_path / 'empty.txt'
    file_path.write_text('\n\n', encoding='utf-8')

    command = ChunkModeCommand(mode='paragraph', value=1, auto_yes=True)
    client = SequencedChunkClient(responses=[])
    outputs: list[str] = []
    run_chunk_mode(
        command=command,
        client=client,
        input_fn=_iter_input([str(file_path), 'summarize']),
        output_fn=outputs.append,
    )

    assert outputs[-1] == 'Файл пустой. Обработка не требуется.'
    assert client.calls == []


def test_run_chunk_mode_manual_confirm_abort(tmp_path: Path) -> None:
    file_path = tmp_path / 'text.txt'
    file_path.write_text('p1\np2', encoding='utf-8')

    command = ChunkModeCommand(mode='paragraph', value=1, auto_yes=False)
    client = SequencedChunkClient(responses=['ok'])
    outputs: list[str] = []
    run_chunk_mode(
        command=command,
        client=client,
        input_fn=_iter_input([str(file_path), 'summarize', '\\q']),
        output_fn=outputs.append,
    )

    assert 'Обработка файла прервана пользователем.' in outputs
    assert len(client.calls) == 1


def test_run_chunk_mode_wait_loop_then_continue(tmp_path: Path) -> None:
    file_path = tmp_path / 'text.txt'
    file_path.write_text('p1\np2', encoding='utf-8')

    command = ChunkModeCommand(mode='paragraph', value=1, auto_yes=False)
    client = SequencedChunkClient(responses=['first', 'second'])
    outputs: list[str] = []
    run_chunk_mode(
        command=command,
        client=client,
        input_fn=_iter_input([str(file_path), 'summarize', 'go', '']),
        output_fn=outputs.append,
    )

    assert any('Для перехода к следующему чанку' in line for line in outputs)
    assert outputs[-1] == 'Обработка файла завершена.'
    assert len(client.calls) == 2


def test_run_chunk_mode_client_errors_are_handled(tmp_path: Path) -> None:
    file_path = tmp_path / 'text.txt'
    file_path.write_text('p1\np2\np3', encoding='utf-8')

    command = ChunkModeCommand(mode='paragraph', value=1, auto_yes=True)
    client = SequencedChunkClient(responses=[KeyboardInterrupt(), LLMClientError('bad'), 'ok'])
    outputs: list[str] = []
    run_chunk_mode(
        command=command,
        client=client,
        input_fn=_iter_input([str(file_path), 'summarize']),
        output_fn=outputs.append,
    )

    assert any(
        line == 'Запрос прерван пользователем. Переходим к следующему чанку.' for line in outputs
    )
    assert any('Ошибка LLM: bad' == line for line in outputs)
    assert any('assistant> ok' == line for line in outputs)
    assert outputs[-1] == 'Обработка файла завершена.'
