# agentmem — долговременная память для AI-агентов

Одна база памяти на все проекты: гибридный RAG-поиск, LLM-извлечение фактов с версионированием, core-память, MCP-сервер для Claude Code и REST API для любых языков. Всё хранится в одном SQLite-файле, обязательная зависимость — только `numpy`.

```
                 ┌─────────── add_messages(conversation) ───────────┐
                 │  LLM: extract facts → compare with similar ones  │
                 │  ADD │ UPDATE (supersede, old kept) │ DELETE │ NONE│
                 └──────────────────────┬───────────────────────────┘
remember(text) ─► chunk ─► embed ─► dedup ─► SQLite: rows + vectors + FTS5 + history + links + core
recall(query)  ─► vector top-N ┐                                     │
                  BM25 top-N   ┴► fuse ► + recency + importance ► rerank? ► MMR? ► top-k
build_context(query) ─► core blocks + top-k  ─► строка для system prompt
```

## Что умеет

**Поиск**
- Гибрид: `alpha·cosine + (1−alpha)·BM25`, плюс бонусы за свежесть (затухание с периодом полураспада) и важность.
- Реранкер второго этапа: локальный cross-encoder (мультиязычный) или LLM.
- MMR-диверсификация: не отдаёт пять почти одинаковых воспоминаний.
- Фильтры по метаданным с операторами `$eq $ne $gt $gte $lt $lte $in $nin $exists $contains`, вложенные ключи (`owner.name`).
- Поиск сразу по нескольким неймспейсам: `namespace=["user", "project:shop"]`.
- Время: `since="7d"`, `until=...`, и **time travel** `as_of=...` — что было верно в тот момент.

**Управление памятью (как в mem0, но локально)**
- `add_messages(conversation)` — LLM вытаскивает факты из диалога и сверяет с похожими существующими: добавляет новое, **обновляет изменившееся** (старая версия остаётся в истории), инвалидирует устаревшее, пропускает дубли.
- `reflect()` — сводит эпизоды в устойчивые выводы со ссылками на источники (как в Generative Agents).
- Версионирование: `supersede()`, `lineage()`, полная история событий по каждой записи.
- Core-память (как в Letta/MemGPT): маленькие блоки «всегда в контексте» — профиль пользователя, правила проекта. Слои: `user` → `project:x` (проект перекрывает).
- Дедупликация (точная и семантическая), TTL, `prune()` с лимитом и защитой `pinned`.

**Эксплуатация**
- Одна база на машине: `~/.agentmem/memory.db` + `~/.agentmem/config.toml`, переменные `AGENTMEM_*`.
- Несколько процессов на одной базе (MCP-сервер, скрипты, REST): WAL и автоматическая инвалидация индекса, когда пишет другой процесс.
- Миграции схемы — база, созданная старой версией, обновляется сама.
- Экспорт/импорт в JSONL (бэкап, перенос), `reembed` — переиндексация под другой эмбеддер без потери данных.
- Защита от prompt-injection в LLM-промптах: диалог и память передаются как данные в тегах, а не как инструкции.

**Интерфейсы**
- Python API, CLI `agentmem`, MCP-сервер `agentmem-mcp`, REST API `agentmem serve` + Python-клиент без зависимостей.

## Установка

```bash
pip install "agentmem[all] @ git+https://github.com/shubandaniil-beep/agent-rag-memory.git"
```

Только ядро (без нейросетей и серверов):

```bash
pip install git+https://github.com/shubandaniil-beep/agent-rag-memory.git
```

Extras: `st` (sentence-transformers: эмбеддинги + реранкер локально), `anthropic` (Claude для извлечения фактов), `mcp`, `server` (FastAPI), `openai` (эмбеддинги через OpenAI-совместимый API), `all`.

## Настройка один раз на машину

`~/.agentmem/config.toml`:

```toml
db = "~/.agentmem/memory.db"
namespace = "user"
embedder = "st"          # hashing | st[:model] | openai[:model]
llm = "anthropic"        # anthropic[:model] | none — нужен для add_messages / reflect
reranker = "none"        # cross-encoder[:model] | llm | none
```

Приоритет: аргументы → переменные окружения (`AGENTMEM_DB`, `AGENTMEM_NAMESPACE`, `AGENTMEM_EMBEDDER`, `AGENTMEM_LLM`, `AGENTMEM_RERANKER`) → файл → значения по умолчанию. Проверить: `agentmem config`.

Для LLM-функций нужен ключ Anthropic: `ANTHROPIC_API_KEY` или `ant auth login`.

**Соглашение по неймспейсам**: `user` — личное (предпочтения, стиль), `project:<имя>` — всё по проекту, `agent:<имя>` — внутреннее состояние конкретного агента.

## Python

```python
from agentmem import AgentMemory

mem = AgentMemory.from_config(namespace="project:shop")   # всё из config.toml

# факты
mem.remember("Оплата идёт через Stripe, вебхуки на /api/stripe", importance=0.8,
             metadata={"area": "billing"})
mem.remember(open("docs/runbook.md").read(), kind="document", source="runbook.md")  # чанкуется

# core-память: всегда попадает в контекст
mem.core_set("profile", "Даниил, пишет на Python, любит короткие ответы", namespace="user")
mem.core_set("rules", "Тесты через pytest, без моков БД")

# поиск по личной + проектной памяти
for r in mem.recall("как устроены платежи?", namespace=["user", "project:shop"], k=5, mmr=0.7):
    print(f"{r.score:.2f}", r.memory.text)

# готовый блок для промпта
context = mem.build_context("ошибка в вебхуке", namespace=["user", "project:shop"])
```

### Обучение на диалогах (нужен LLM)

```python
ops = mem.add_messages([
    {"role": "user", "content": "Мы переехали со Stripe на Paddle, и я теперь на Helix вместо Vim"},
    {"role": "assistant", "content": "Понял, учту."},
])
# [{'action': 'UPDATE', 'text': 'Оплата идёт через Paddle ...', 'previous_text': 'Оплата идёт через Stripe ...'}, ...]

mem.lineage(ops[0]["id"])                 # все версии факта, новые первыми
mem.recall("платежи", as_of="2026-01-01")  # как было на 1 января
mem.reflect()                              # выводы из накопившихся эпизодов
```

Цикл агента на Claude: [examples/claude_agent.py](examples/claude_agent.py). Без API-ключа: [examples/basic_agent.py](examples/basic_agent.py).

### Основной API

| Метод | Что делает |
|---|---|
| `remember(text, kind=, metadata=, importance=, ttl=, source=, namespace=)` | сохранить → список id |
| `remember_many(items)` | пакетно, одна транзакция, батч-эмбеддинги |
| `recall(query, k=, namespace=, kinds=, filters=, since=, until=, as_of=, alpha=, rerank=, mmr=)` | поиск → `SearchResult` |
| `build_context(query, k=, max_chars=, include_core=)` | core + воспоминания строкой |
| `add_messages(messages, infer=True, keep_raw=False)` | извлечь и согласовать факты |
| `reflect(since=, min_items=)` | эпизоды → выводы |
| `supersede(id, new_text)` / `lineage(id)` / `history(id)` | версии и аудит |
| `core_set / core_get / core_delete / core(namespace=[...])` | core-память |
| `forget(id)` / `forget(kinds=, filters=, since=)` / `clear(ns)` | удаление |
| `prune(max_items=, superseded_days=)` | уборка |
| `export_jsonl / import_jsonl / reembed(embedder)` | бэкап, перенос, переиндексация |
| `scoped("ns")` | тот же объект, привязанный к неймспейсу |

## Claude Code / Claude Desktop (MCP)

```bash
claude mcp add agentmem --scope user -- agentmem-mcp
```

Сервер берёт настройки из `~/.agentmem/config.toml`. Инструменты: `recall`, `get_context`, `remember`, `add_conversation`, `update_memory`, `forget`, `list_memories`, `core_memory_get`, `core_memory_set`, `memory_stats`. Сервер сам подсказывает модели, когда их вызывать.

Claude Desktop (`claude_desktop_config.json`):

```json
{ "mcpServers": { "agentmem": { "command": "agentmem-mcp" } } }
```

Чтобы агент в проекте пользовался памятью, добавьте в `CLAUDE.md` проекта:

```markdown
Memory: at the start of a task call agentmem `get_context` with namespaces ["user", "project:<name>"].
Save durable decisions and fixes with `remember` (namespace "project:<name>").
```

## REST API (любой язык, другая машина)

```bash
AGENTMEM_API_KEY=secret agentmem serve --port 8765
```

| | |
|---|---|
| `POST /memories` | сохранить |
| `GET /memories`, `GET/PATCH/DELETE /memories/{id}` | список, чтение, правка, удаление |
| `POST /memories/{id}/supersede`, `GET /memories/{id}/history` | версии |
| `POST /search`, `POST /context` | поиск, контекст |
| `POST /messages` | обучение на диалоге |
| `GET /core`, `PUT/DELETE /core/{key}` | core-память |
| `GET /stats`, `GET /health` | |

Документация OpenAPI — на `/docs`. Python-клиент:

```python
from agentmem import MemoryClient
mem = MemoryClient("http://127.0.0.1:8765", api_key="secret", namespace="project:shop")
mem.remember("CI на GitHub Actions")
print(mem.build_context("где CI?"))
```

По умолчанию сервер слушает только `127.0.0.1`. Наружу — только за TLS-прокси и с `AGENTMEM_API_KEY`.

## CLI

```bash
agentmem add "Деплой через GitHub Actions" -n project:shop --meta team=infra --importance 0.8
agentmem ingest ./docs -n project:shop
agentmem search "как деплоить" -n user,project:shop --mmr 0.7
agentmem search "деплой" --filter team=infra --since 30d --json
agentmem context "деплой" -n user,project:shop
agentmem learn chat.json -n project:shop          # извлечь факты из диалога (нужен --llm/config)
agentmem core set rules "Только pytest" -n project:shop
agentmem show 3f2a91c0                             # запись + история + связи
agentmem supersede 3f2a91c0 "Деплой через Buildkite"
agentmem reflect -n project:shop
agentmem prune --max-items 5000 --dry-run
agentmem export backup.jsonl && agentmem import backup.jsonl
agentmem reembed st                                # переехать на нейросетевой эмбеддер
agentmem stats
```

## Эмбеддеры и реранкеры

| | Когда |
|---|---|
| `HashingEmbedder` (`hashing`, по умолчанию) | тесты, офлайн. Лексический: ловит общие слова и формы слов, **не синонимы** |
| `SentenceTransformerEmbedder` (`st`) | локально и бесплатно, мультиязычная модель (русский + английский), 384d. **Рекомендуется для реальной работы** |
| `OpenAIEmbedder` (`openai`) | OpenAI-совместимый API, `base_url=` для Ollama/vLLM |
| `CallableEmbedder(fn, dim, name)` | любой другой провайдер |
| `CrossEncoderReranker` (`cross-encoder`) | точнее ранжирование топ-кандидатов, локально |
| `LLMReranker` (`llm`) | реранкинг через Claude, дороже и медленнее |

Имя и размерность эмбеддера записаны в базе; открыть её другим нельзя (`EmbedderMismatchError`) — используйте `reembed`.

LLM по умолчанию — `claude-opus-5-5` через официальный SDK `anthropic`, структурированный JSON-вывод (`output_config.format`) и серверный fallback при отказе модели (`fallbacks="default"`; на Bedrock/Vertex/Foundry передайте `AnthropicLLM(fallbacks=False)`). Модель и `effort` настраиваются: `AnthropicLLM("claude-opus-5-5", effort="low")`. Любой другой LLM подключается через `CallableLLM(fn)`.

## Производительность

`python scripts/bench.py --n 50000` на MacBook (Apple Silicon), вектора 384d, словарь с распределением Zipf, дедуп включён:

| записей | вставка `remember_many` | одиночная `remember` | `recall` k=10 p50 / p95 | размер БД |
|---|---|---|---|---|
| 10 000 | ~3 200/с | ~1 400/с | 13 / 15 мс | 27 МБ |
| 50 000 | ~800/с | ~400/с | 53 / 64 мс | 133 МБ |

Без учёта времени самой модели эмбеддингов. Векторный поиск — брутфорс по матрице в памяти (≈2 мс на 30k), основная доля — BM25. Комфортно до ~100k записей на базу; дальше стоит вынести вектора в ANN-индекс.

## Устройство

- `memories` — текст, метаданные (JSON), float32-вектор, версии (`superseded_by/at`); `memories_fts` — FTS5 (`unicode61`), синхронизация триггерами; `history` — журнал событий; `links` — связи (`supersedes`, `derived_from`); `core_blocks`; `meta` — версия схемы и эмбеддер.
- Векторный индекс в памяти процесса: колонки numpy, растут удвоением, при локальных вставках дописываются, при записи другим процессом (`PRAGMA data_version`) перестраиваются.
- BM25: запрос из слов с префиксным стеммингом (`памяти` → `"памяти" OR "памя"*`), слишком частые слова (>20% документов) отбрасываются, спецсимволы FTS экранированы.

## Разработка

```bash
git clone https://github.com/shubandaniil-beep/agent-rag-memory.git && cd agent-rag-memory
pip install -e ".[dev,server]"
pytest
```

## Лицензия

MIT
