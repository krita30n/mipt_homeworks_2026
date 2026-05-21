# GigaVibeMiptCode

Консольный AI-ассистент на Python для общения с локальной или удалённой LLM через
OpenAI-compatible API.

## Что реализовано

- Интерактивный чат с LLM, streaming-выводом и историей сообщений.
- Контроль контекста по `limit_message` и `limit_chars`.
- Конфигурация через `config.yaml` и переменные окружения.
- Приоритет переменных окружения над YAML.
- Обработка `KeyboardInterrupt` во время ожидания ответа модели.
- Подстановка текстовых файлов в prompt по шаблону `@::/path/to/file::`.
- Интерактивный chunk-режим обработки больших файлов: `/file_chunk` и `/filechunk`.
- Команды `\q` для выхода и `/reset` для очистки истории.
- Автопроверка и скачивание отсутствующей модели для Ollama.
- Unit-тесты и HTML-отчёт покрытия в `final_project/htmlcov`.

## Поддерживаемые клиенты

Основной чат-клиент использует OpenAI-compatible endpoint `/v1/chat/completions`.

| Клиент | Пример `api_host` | `provider` | Особенности |
| --- | --- | --- | --- |
| Ollama | `http://localhost:11434/v1/` | `ollama` или `auto` | Можно автоматически скачать отсутствующую модель. |
| LM Studio | `http://localhost:1234/v1/` | `openai_compatible` | Модель должна быть загружена в LM Studio вручную. |
| llama.cpp server | `http://localhost:8080/v1/` | `openai_compatible` | Сервер должен быть уже запущен с нужной моделью. |
| Другой OpenAI-compatible API | URL провайдера | `openai_compatible` | Нужны `api_host`, `api_key`, `model`. |

Автоскачивание реализовано только для Ollama

## Установка

```bash
uv sync
```

Если `uv` недоступен, используйте готовую `.venv` или установите зависимости вручную:

```bash
python -m pip install openai PyYAML
```

Для тестов дополнительно нужны `pytest`, `pytest-cov`, `ruff`, `mypy`.

## Конфигурация

Настройки можно задать в `final_project/config.yaml` или `config.yaml` в корне
репозитория. Переменные окружения имеют приоритет над YAML, кроме `system_prompt`:
он задаётся только в YAML.

Минимальный YAML для Ollama:

```yaml
api_host: http://localhost:11434/v1/
api_key: ollama
model: gemma3:270m
provider: auto
limit_message: 20
limit_chars: 2000
temperature: 0.7
system_prompt: You are an assistant for Python backend tasks.
```

Дополнительные параметры:

- `provider`: `auto`, `ollama`, `openai_compatible`.
- Для обратной совместимости `lm_studio` и `llama_cpp` принимаются как алиасы и автоматически нормализуются в `openai_compatible`.
- `auto_pull_model`: `true` или `false`; по умолчанию включён только для Ollama.
- `ollama_host`: native endpoint Ollama, например `http://localhost:11434`.
- `model_check_timeout`: timeout проверки модели в секундах, по умолчанию `10`.
- `model_pull_timeout`: timeout скачивания модели в секундах, по умолчанию `3600`.

Поддерживаемые переменные окружения:

```bash
export API_HOST=http://localhost:11434/v1/
export API_KEY=ollama
export MODEL=gemma3:270m
export PROVIDER=ollama
export AUTO_PULL_MODEL=true
export LIMIT_MESSAGE=20
export LIMIT_CHARS=2000
export TEMPERATURE=0.7
export OLLAMA_HOST=http://localhost:11434
export MODEL_CHECK_TIMEOUT=10
export MODEL_PULL_TIMEOUT=3600
```

Если модель Ollama не установлена, приложение спросит:

```text
Выбранная модель не установлена, установить? y/n
```

При ответе `n` программа завершится с сообщением `Выход из программы.`. При `y`
начнётся скачивание модели через Ollama API. Во время скачивания приложение
выводит статусы Ollama и прогресс по слоям модели, если Ollama передаёт поля
`completed` и `total`.

## Запуск

```bash
python -m final_project.gigavibe.main
```

Через локальную виртуальную среду:

```bash
./.venv/bin/python -m final_project.gigavibe.main
```

## Команды в чате

- `\q` — выход из программы.
- `/reset` — очистка истории и экрана.
- `/file_chunk` — chunk-режим по одному абзацу.
- `/filechunk` — алиас команды.
- `/file_chunk paragraph=3` — обработка по 3 абзаца.
- `/filechunk len=150` — обработка по 150 символов.
- `/filechunk paragraph=3 -y` — обработка всех чанков подряд.

Пример attachment:

```text
Проверь ошибку в коде @::/Users/nemo/dev/main.py::
```

Максимальный размер одного прикрепляемого файла: 5 МБ. Файл должен быть текстовым
UTF-8.

## Тесты и проверки

```bash
python -m pytest final_project/tests -q
python -m ruff check final_project/gigavibe final_project/tests --config final_project/ruff.toml
python -m mypy final_project/gigavibe final_project/tests
```

Coverage:

```bash
python -m pytest final_project/tests \
  --cov=final_project/gigavibe \
  --cov-report=term-missing \
  --cov-report=html:final_project/htmlcov \
  --cov-fail-under=50
```

Как запустить именно `coverage.py` напрямую:

```bash
python -m coverage run -m pytest final_project/tests
python -m coverage report -m
python -m coverage html -d final_project/htmlcov
```

После этого откройте отчёт:

- `final_project/htmlcov/index.html`

Если используете `uv`, замените `python -m ...` на `uv run python -m ...`.
