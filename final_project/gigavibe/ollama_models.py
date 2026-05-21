from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, cast
from urllib.error import HTTPError
from urllib.request import Request, urlopen


class OllamaModelError(RuntimeError):
    pass


ProgressFn = Callable[[str], None]


@dataclass(slots=True)
class OllamaModelManager:
    host: str
    timeout: float
    pull_timeout: float = 3600.0

    def has_model(self, model: str) -> bool:
        response = self._request_json(method='GET', path='/api/tags')
        models = response.get('models', [])
        if not isinstance(models, list):
            raise OllamaModelError('Ollama вернула некорректный список моделей.')

        for item in models:
            if not isinstance(item, dict):
                continue
            name = item.get('name')
            model_name = item.get('model')
            if name == model or model_name == model:
                return True

        return False

    def pull_model(self, model: str, on_progress: ProgressFn | None = None) -> None:
        saw_response = False
        last_message = ''
        for response in self._request_json_lines(
            method='POST',
            path='/api/pull',
            payload={'name': model, 'stream': True},
            timeout=self.pull_timeout,
        ):
            saw_response = True
            error = response.get('error')
            if error is not None:
                raise OllamaModelError(_format_pull_error(str(error)))

            message = _format_pull_progress(response)
            if on_progress is not None and message != '' and message != last_message:
                on_progress(message)
                last_message = message

        if not saw_response:
            raise OllamaModelError('Ollama не вернула статус скачивания модели.')

    def _request_json(
        self,
        *,
        method: str,
        path: str,
        payload: dict[str, object] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        data: bytes | None = None
        headers: dict[str, str] = {}
        if payload is not None:
            data = json.dumps(payload).encode('utf-8')
            headers['Content-Type'] = 'application/json'

        request = Request(
            _build_url(self.host, path),
            data=data,
            headers=headers,
            method=method,
        )

        try:
            with urlopen(request, timeout=self.timeout if timeout is None else timeout) as response:
                raw_body = response.read()
        except HTTPError as exc:
            raise OllamaModelError(f'Ollama API вернула HTTP {exc.code}.') from exc
        except OSError as exc:
            raise OllamaModelError(f'Не удалось обратиться к Ollama: {exc}') from exc

        if raw_body == b'':
            return {}

        try:
            loaded = json.loads(raw_body.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OllamaModelError('Ollama вернула некорректный JSON.') from exc

        if not isinstance(loaded, dict):
            raise OllamaModelError('Ollama вернула JSON не в формате объекта.')
        return cast(dict[str, Any], loaded)

    def _request_json_lines(
        self,
        *,
        method: str,
        path: str,
        payload: dict[str, object],
        timeout: float,
    ) -> Iterator[dict[str, Any]]:
        data = json.dumps(payload).encode('utf-8')
        request = Request(
            _build_url(self.host, path),
            data=data,
            headers={'Content-Type': 'application/json'},
            method=method,
        )

        try:
            with urlopen(request, timeout=timeout) as response:
                for line in response:
                    if line.strip():
                        yield _parse_json_line(line)
        except HTTPError as exc:
            raise OllamaModelError(f'Ollama API вернула HTTP {exc.code}.') from exc
        except OSError as exc:
            raise OllamaModelError(f'Не удалось обратиться к Ollama: {exc}') from exc


def _build_url(host: str, path: str) -> str:
    return f'{host.rstrip("/")}/{path.lstrip("/")}'


def _parse_json_line(line: bytes) -> dict[str, Any]:
    try:
        loaded = json.loads(line.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OllamaModelError('Ollama вернула некорректный streaming JSON.') from exc

    if not isinstance(loaded, dict):
        raise OllamaModelError('Ollama вернула streaming JSON не в формате объекта.')
    return cast(dict[str, Any], loaded)


def _format_pull_progress(response: dict[str, Any]) -> str:
    status = response.get('status')
    if not isinstance(status, str) or status == '':
        return ''

    total = _pick_int(response.get('total'))
    completed = _pick_int(response.get('completed'))
    if total is None or completed is None or total <= 0:
        return status

    percent = completed / total * 100
    return f'{status}: {_format_bytes(completed)} / {_format_bytes(total)} ({percent:.1f}%)'


def _format_pull_error(error: str) -> str:
    message = f'Ollama не смогла скачать модель: {error}'
    normalized = error.lower()
    if 'registry.ollama.ai' in normalized or 'i/o timeout' in normalized:
        return (
            f'{message}\n'
            'Проверьте доступ к registry.ollama.ai, VPN/proxy/firewall и DNS. '
            'Для проверки можно выполнить в терминале: ollama pull <model>.'
        )
    return message


def _pick_int(value: object) -> int | None:
    if isinstance(value, int):
        return value
    return None


def _format_bytes(value: int) -> str:
    units = ['B', 'KB', 'MB', 'GB', 'TB']
    size = float(value)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f'{size:.1f} {unit}'
        size /= 1024

    return f'{size:.1f} TB'
