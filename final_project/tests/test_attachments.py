from __future__ import annotations

from pathlib import Path

import pytest

from final_project.gigavibe.attachments import AttachmentError, inject_file_contents


def test_inject_file_contents(tmp_path: Path) -> None:
    file_path = tmp_path / 'snippet.py'
    file_path.write_text('print(1)', encoding='utf-8')

    result = inject_file_contents(f'Проверь код @::{file_path}::')

    assert result == 'Проверь код\nprint(1)'


def test_multiple_files(tmp_path: Path) -> None:
    file1 = tmp_path / 'a.txt'
    file2 = tmp_path / 'b.txt'
    file1.write_text('aaa', encoding='utf-8')
    file2.write_text('bbb', encoding='utf-8')

    result = inject_file_contents(f'@::{file1}:: @::{file2}::')

    assert result == 'aaa\nbbb'


def test_file_not_exists(tmp_path: Path) -> None:
    missing = tmp_path / 'missing.py'

    with pytest.raises(AttachmentError, match='Файл не найден'):
        _ = inject_file_contents(f'@::{missing}::')


def test_file_size_limit(tmp_path: Path) -> None:
    file_path = tmp_path / 'big.txt'
    file_path.write_text('x' * 10, encoding='utf-8')

    with pytest.raises(AttachmentError, match='Файл больше 5 МБ'):
        _ = inject_file_contents(f'@::{file_path}::', max_file_size=2)
