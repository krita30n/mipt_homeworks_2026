from __future__ import annotations

import json
from dataclasses import dataclass
from email.message import Message
from typing import Iterator, cast
from urllib.error import HTTPError
from urllib.request import Request

import pytest

import final_project.gigavibe.ollama_models as ollama_module
from final_project.gigavibe.ollama_models import OllamaModelError, OllamaModelManager


@dataclass
class _FakeHTTPResponse:
    body: bytes = b''
    lines: list[bytes] | None = None

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body

    def __iter__(self) -> Iterator[bytes]:
        return iter([] if self.lines is None else self.lines)


class _URLopener:
    def __init__(self, responses: list[object]) -> None:
        self._responses = responses
        self.calls: list[tuple[Request, float | None]] = []

    def __call__(self, request: Request, timeout: float | None = None) -> _FakeHTTPResponse:
        self.calls.append((request, timeout))
        response = self._responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return cast(_FakeHTTPResponse, response)


def _manager() -> OllamaModelManager:
    return OllamaModelManager(host='http://localhost:11434', timeout=3.0, pull_timeout=20.0)


def test_has_model_finds_name_and_model_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    opener = _URLopener(
        responses=[
            _FakeHTTPResponse(
                body=json.dumps(
                    {'models': [{'name': 'gemma3:270m'}, {'model': 'qwen3.5:0.8b'}]},
                ).encode('utf-8'),
            ),
        ],
    )
    monkeypatch.setattr(ollama_module, 'urlopen', opener)

    manager = _manager()

    assert manager.has_model('gemma3:270m') is True


def test_has_model_rejects_invalid_models_structure(monkeypatch: pytest.MonkeyPatch) -> None:
    opener = _URLopener(responses=[_FakeHTTPResponse(body=b'{"models":"bad"}')])
    monkeypatch.setattr(ollama_module, 'urlopen', opener)

    with pytest.raises(OllamaModelError, match='некорректный список'):
        _ = _manager().has_model('gemma3:270m')


def test_request_json_maps_http_error_to_ollama_error(monkeypatch: pytest.MonkeyPatch) -> None:
    opener = _URLopener(
        responses=[
            HTTPError(
                url='http://localhost',
                code=503,
                msg='down',
                hdrs=Message(),
                fp=None,
            ),
        ],
    )
    monkeypatch.setattr(ollama_module, 'urlopen', opener)

    with pytest.raises(OllamaModelError, match='HTTP 503'):
        _ = _manager().has_model('m')


def test_request_json_rejects_invalid_json(monkeypatch: pytest.MonkeyPatch) -> None:
    opener = _URLopener(responses=[_FakeHTTPResponse(body=b'{not-json')])
    monkeypatch.setattr(ollama_module, 'urlopen', opener)

    with pytest.raises(OllamaModelError, match='некорректный JSON'):
        _ = _manager().has_model('m')


def test_pull_model_reports_progress_and_deduplicates(monkeypatch: pytest.MonkeyPatch) -> None:
    opener = _URLopener(
        responses=[
            _FakeHTTPResponse(
                lines=[
                    b'{"status":"pulling manifest"}\n',
                    b'{"status":"pulling manifest"}\n',
                    b'{"status":"pulling layer","completed":512,"total":1024}\n',
                    b'{"status":"success"}\n',
                ],
            ),
        ],
    )
    monkeypatch.setattr(ollama_module, 'urlopen', opener)
    progress: list[str] = []

    _manager().pull_model('gemma3:270m', on_progress=progress.append)

    assert progress == [
        'pulling manifest',
        'pulling layer: 512.0 B / 1.0 KB (50.0%)',
        'success',
    ]


def test_pull_model_no_streamed_responses_is_error(monkeypatch: pytest.MonkeyPatch) -> None:
    opener = _URLopener(responses=[_FakeHTTPResponse(lines=[])])
    monkeypatch.setattr(ollama_module, 'urlopen', opener)

    with pytest.raises(OllamaModelError, match='не вернула статус скачивания'):
        _manager().pull_model('gemma3:270m')


def test_pull_model_stream_error_is_wrapped_with_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    opener = _URLopener(
        responses=[
            _FakeHTTPResponse(
                lines=[
                    b'{"error":"dial tcp: i/o timeout to registry.ollama.ai"}\n',
                ],
            ),
        ],
    )
    monkeypatch.setattr(ollama_module, 'urlopen', opener)

    with pytest.raises(OllamaModelError, match='registry.ollama.ai'):
        _manager().pull_model('gemma3:270m')


def test_pull_model_rejects_invalid_streaming_json(monkeypatch: pytest.MonkeyPatch) -> None:
    opener = _URLopener(responses=[_FakeHTTPResponse(lines=[b'not-json\n'])])
    monkeypatch.setattr(ollama_module, 'urlopen', opener)

    with pytest.raises(OllamaModelError, match='streaming JSON'):
        _manager().pull_model('gemma3:270m')
