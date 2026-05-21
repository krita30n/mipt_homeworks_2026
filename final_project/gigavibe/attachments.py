from __future__ import annotations

import re
from pathlib import Path

_MAX_FILE_SIZE = 5 * 1024 * 1024
_ATTACHMENT_PATTERN = re.compile(r'@::(.*?)::')


class AttachmentError(RuntimeError):
    pass


def inject_file_contents(text: str, *, max_file_size: int = _MAX_FILE_SIZE) -> str:
    paths = _extract_attachment_paths(text)
    if not paths:
        return text

    base_text = _strip_attachment_placeholders(text)
    file_contents = [read_text_file(Path(path), max_file_size=max_file_size) for path in paths]

    parts = [base_text, *file_contents]
    return '\n'.join(part for part in parts if part != '')


def read_text_file(path: Path, *, max_file_size: int = _MAX_FILE_SIZE) -> str:
    if not path.exists():
        raise AttachmentError(f'Файл не найден: {path}')
    if not path.is_file():
        raise AttachmentError(f'Это не файл: {path}')

    try:
        size = path.stat().st_size
    except OSError as exc:
        raise AttachmentError(f'Не удалось получить размер файла: {path}') from exc

    if size > max_file_size:
        raise AttachmentError(f'Файл больше 5 МБ: {path}')

    try:
        return path.read_text(encoding='utf-8')
    except UnicodeDecodeError as exc:
        raise AttachmentError(f'Файл должен быть текстовым UTF-8: {path}') from exc
    except OSError as exc:
        raise AttachmentError(f'Не удалось прочитать файл: {path}') from exc


def _extract_attachment_paths(text: str) -> list[str]:
    return [match.group(1).strip() for match in _ATTACHMENT_PATTERN.finditer(text)]


def _strip_attachment_placeholders(text: str) -> str:
    return _ATTACHMENT_PATTERN.sub('', text).strip()
