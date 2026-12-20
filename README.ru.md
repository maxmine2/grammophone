# grammophone (RU)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maxmine2/grammophone/blob/v1.0/notebooks/grammophone_colab.ipynb)

Инструмент исправления русского текста: орфография (SAGE v1.1.0), пунктуация,
правила грамматики и опциональный LLM-арбитраж. Выводит M2, исправленный текст,
debug JSON и HTML-отчёт. Все модули работают по принципу fail-soft: отсутствующие
веса, модели или ключи логируются и пропускаются, а валидный M2 всё равно создаётся.

## Установка

```bash
pip install git+https://github.com/maxmine2/grammophone.git@v1.0
```

Требования: Colab T4 (16 GB VRAM), Python 3.10+, интернет.

### Быстрый старт (3 команды)

```bash
grammophone warmup
grammophone doctor
grammophone examples/sample.txt -o out.m2 --format both --llm-backend none
```

`--format both` создаёт `out.m2` и `out.txt`. Для HTML-отчёта:

```bash
grammophone examples/sample.txt -o out.m2 --format both --llm-backend none --debug-json debug.json
grammophone report --debug-json debug.json --input examples/sample.txt --out report.html
```

Несколько файлов можно передать одной командой: модели SAGE, пунктуации и Stanza
загружаются один раз и переиспользуются между файлами. При нескольких входах `-o`
задаёт каталог вывода (`<stem>.m2`/`<stem>.txt`), а `--debug-json debug.json` создаёт
`debug.<stem>.json`; бюджет LLM общий на весь пакет:

```bash
grammophone a.txt b.txt c.txt -o out_dir --format both --debug-json debug.json
```

## Основные возможности

- M2-редактирование: идентичность правки `(sent_idx, start, end, tuple(repl))`.
- Пропуск защищённых токенов (URL, e-mail, @/#, латиница, цифры).
- Модули: `spelling`, `punct`, `rules`; отключение через `--disable slug,...`.
- LLM-бэкенды: OpenRouter decisions, RouterAI decisions, chat-completions; при
  отсутствии ключей — локальный режим.
- Бюджет: `--budget-usd` (по умолчанию 0.05 USD), оценка по токенам.
- Синтетическая оценка: `scripts/make_synthetic_gold.py` + `grammophone eval`.

## Веса пунктуации

Веса не хранятся в репозитории, URL не зашит. Порядок поиска:
`--weights-dir` / `GRAMMOPHONE_WEIGHTS_DIR` → кэш `~/.cache/grammophone/punct-v1/`
(маркер `.complete` с sha256) → `--weights-url` / `GRAMMOPHONE_WEIGHTS_URL`
(архив `.tar.gz`, опционально `GRAMMOPHONE_WEIGHTS_SHA256`) → иначе модуль
пунктуации отключается с понятной ошибкой.

Упаковка архива: `python scripts/pack_weights.py path/to/weights_dir -o punct-v1.tar.gz`.
Состав архива: `config.json`, `model.safetensors` (fp16), файлы токенизатора, `labels.json`.
Целевой размер архива ~808 MiB (по условию задачи; локально не проверялся).

## Переменные окружения

| Переменная | Назначение |
| --- | --- |
| `OPENROUTER_API_KEY` | Ключ OpenRouter decisions |
| `ROUTERAI_API_KEY` | Ключ RouterAI decisions |
| `GRAMMOPHONE_ROUTERAI_BASE_URL` | Базовый URL RouterAI |
| `GRAMMOPHONE_ROUTERAI_DECISIONS_MODEL` | Модель RouterAI |
| `GRAMMOPHONE_CHAT_MODEL` | Модель chat-бэкенда (по умолчанию `anthropic/claude-haiku-5.5`) |
| `GRAMMOPHONE_CHAT_BASE_URL` / `GRAMMOPHONE_CHAT_API_KEY` | Chat-бэкенд |
| `GRAMMOPHONE_PRICE_IN_<NAME>` / `_OUT_<NAME>` | Цена за 1M токенов (USD) |
| `GRAMMOPHONE_WEIGHTS_DIR` / `_URL` / `_SHA256` | Веса пунктуации |
| `GRAMMOPHONE_SAGE_MODEL` / `_TOKENIZER` | Модель/токенизатор SAGE |
| `GRAMMOPHONE_HF_CACHE` | Кэш Hugging Face |

`GRAMMOPHONE_LLM_BACKEND` упомянут в исходном ТЗ, но текущий CLI его не читает:
используйте `--llm-backend`.

## Ограничения

- Реальная модель пунктуации не запущена: не передан фрагмент инференса для
  `punct_model._build_model_inputs` (стоит `# VERIFY:` с ошибкой).
- Живые Stanza и LLM-бэкенды не проверены в этом окружении; схемы ответов и
  STATE_KEY помечены как unverified в `docs/LLM_BACKENDS.md` и `HANDOFF.md`.
- Оконный проход для предложений >60 слов не реализован.
- Синтетические метрики не равны качеству на реальном тексте.

## Документация

- [README.md](README.md) (EN)
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- [docs/CONFIGURATION.md](docs/CONFIGURATION.md)
- [docs/ERROR_TAXONOMY.md](docs/ERROR_TAXONOMY.md)
- [docs/ORTHOGRAPHY_RULES.md](docs/ORTHOGRAPHY_RULES.md) (каталог правил A–K)
- [docs/EVALUATION.md](docs/EVALUATION.md)
- [docs/LLM_BACKENDS.md](docs/LLM_BACKENDS.md)
- [docs/WEIGHTS.md](docs/WEIGHTS.md)
- [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)
- [docs/CHANGELOG.md](docs/CHANGELOG.md)
- [HANDOFF.md](HANDOFF.md)
