from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest

from final_project.gigavibe.attachments import AttachmentError, inject_file_contents, read_text_file


def test_inject_without_placeholders_returns_text() -> None:
    text = 'обычный текст без вложений'
    assert inject_file_contents(text) == text


def test_directory_path_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(AttachmentError, match='Это не файл'):
        _ = read_text_file(tmp_path)


def test_binary_file_rejected_as_not_utf8(tmp_path: Path) -> None:
    path = tmp_path / 'bin.dat'
    path.write_bytes(b'\xff\xfe\xfd')

    with pytest.raises(AttachmentError, match='текстовым UTF-8'):
        _ = read_text_file(path)


def test_stat_oserror_is_wrapped(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / 'a.txt'
    path.write_text('ok', encoding='utf-8')
    original_exists = Path.exists
    original_is_file = Path.is_file
    original_stat = cast(Any, Path.stat)

    def patched_exists(self: Path) -> bool:
        if self == path:
            return True
        return original_exists(self)

    def patched_is_file(self: Path) -> bool:
        if self == path:
            return True
        return original_is_file(self)

    def patched_stat(self: Path, *args: object, **kwargs: object) -> object:
        if self == path and not kwargs:
            raise OSError('stat failed')
        return original_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'exists', patched_exists)
    monkeypatch.setattr(Path, 'is_file', patched_is_file)
    monkeypatch.setattr(Path, 'stat', patched_stat)

    with pytest.raises(AttachmentError, match='Не удалось получить размер файла'):
        _ = read_text_file(path)


def test_read_oserror_is_wrapped(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / 'a.txt'
    path.write_text('ok', encoding='utf-8')
    original_read_text = cast(Any, Path.read_text)

    def patched_read_text(self: Path, *args: object, **kwargs: object) -> str:
        if self == path:
            raise OSError('read failed')
        return cast(str, original_read_text(self, *args, **kwargs))

    monkeypatch.setattr(Path, 'read_text', patched_read_text)

    with pytest.raises(AttachmentError, match='Не удалось прочитать файл'):
        _ = read_text_file(path)
