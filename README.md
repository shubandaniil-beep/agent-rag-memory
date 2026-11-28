# agentmem — RAG-память для AI-агентов

Лёгкая долговременная память для агентов: один SQLite-файл, векторный поиск + полнотекстовый BM25 (FTS5), неймспейсы на агента, TTL, дедупликация, чанкинг, CLI и MCP-сервер. Единственная обязательная зависимость — `numpy`.

```
remember(text) ──► chunk ──► embed ──► dedup? ──► SQLite (rows + float32 vectors + FTS5)
recall(query)  ──► embed ──► cosine top-N ┐
                          └► BM25 top-N   ┴─► fuse ──► + recency + importance ──► top-k
```

## Возможности

- **Гибридный поиск**: `relevance = alpha·cosine + (1−alpha)·bm25_norm`. `alpha=1` — только вектора, `alpha=0` — только ключевые слова.
- **Скоринг как в Generative Agents**: `score = relevance + w_r·recency + w_i·importance`, recency — экспоненциальное затухание с периодом полураспада (по умолчанию 30 дней) от последнего обращения.
- **Типы памяти**: `episodic` (события, диалоги), `semantic` (факты, предпочтения), `procedural` (как делать), `document` (чанки документов). Можно любые свои строки.
- **Неймспейсы**: изоляция памяти по агентам / пользователям / проектам в одной БД.
- **Метаданные + фильтры**: `filters={"project": "x"}`, `filters={"env": ["dev", "prod"]}`.
- **Дедупликация**: точный дубль (по нормализованному хэшу) или близкий (cosine ≥ 0.95) не создаёт новую запись, а усиливает старую (importance = max, метаданные сливаются). Для длинных документов (несколько чанков) — только точные дубли, так что повторный `ingest` того же файла не плодит копии.
- **TTL**: временные воспоминания (`ttl=3600`) скрываются после истечения, `purge_expired()` удаляет.
- **Чанкинг**: абзацы → предложения → жёсткая нарезка, с перекрытием.
- **Подключаемые эмбеддеры**: встроенный `HashingEmbedder` (без зависимостей, лексический), `sentence-transformers` (локально, мультиязычный), OpenAI-совместимый API (OpenAI, Ollama, vLLM), или любой свой callable.
- **MCP-сервер**: инструменты `remember` / `recall` / `forget` / `memory_stats` для Claude Code, Claude Desktop и любых MCP-клиентов.

## Установка

```bash
pip install git+https://github.com/shubandaniil-beep/agent-rag-memory.git
# с нейросетевыми эмбеддингами / MCP:
pip install "agentmem[st,mcp] @ git+https://github.com/shubandaniil-beep/agent-rag-memory.git"
```

Для разработки:

```bash
git clone https://github.com/shubandaniil-beep/agent-rag-memory.git && cd agent-rag-memory
pip install -e ".[dev,mcp]"
pytest
```

## Быстрый старт (Python)

```python
from agentmem import AgentMemory, SentenceTransformerEmbedder

mem = AgentMemory("memory.db", namespace="support-bot")
# для продакшена: AgentMemory("memory.db", SentenceTransformerEmbedder(), namespace="support-bot")

mem.remember("Пользователь предпочитает короткие ответы на русском", kind="semantic", importance=0.9)
mem.remember("12.03 пользователь жаловался на ошибку E1234 при логине", kind="episodic",
             metadata={"user_id": 42})
mem.remember(open("docs/runbook.md").read(), kind="document", source="runbook.md")  # чанкуется

for r in mem.recall("как отвечать этому пользователю?", k=3):
    print(f"{r.score:.2f}", r.memory.kind, r.memory.text)

# готовый блок для system prompt
context = mem.build_context("ошибка при логине", k=5, max_chars=2000)
```

### Цикл агента

```python
def agent_turn(user_msg: str) -> str:
    context = mem.build_context(user_msg, k=5)
    reply = llm(system=f"Ты ассистент.\n\n{context}", user=user_msg)
    mem.remember(f"User: {user_msg}\nAssistant: {reply}", kind="episodic", importance=0.3)
    return reply
```

Полный пример: [examples/basic_agent.py](examples/basic_agent.py).

### Основной API

| Метод | Что делает |
|---|---|
| `remember(text, kind=, metadata=, importance=, ttl=, source=, namespace=, chunk=, dedup=)` | сохранить, вернуть список id |
| `remember_many(items, **defaults)` | пакетно |
| `recall(query, k=, kinds=, filters=, alpha=, recency_weight=, importance_weight=, half_life_days=, min_relevance=)` | гибридный поиск → `SearchResult` |
| `build_context(query, k=, max_chars=, header=)` | строка для промпта |
| `update(id, text=, metadata=, importance=)` | изменить (текст переэмбеддится) |
| `forget(id \| ids)` / `forget(kinds=, filters=, parent_id=)` | удалить |
| `clear(namespace)` / `purge_expired()` | очистить неймспейс / просроченное |
| `scoped("agent-2")` | вид на другой неймспейс в той же БД |
| `list()`, `get(id)`, `count()`, `stats()` | чтение |

## CLI

```bash
agentmem --db memory.db -n my-agent add "Деплой идёт через GitHub Actions" --meta team=infra --importance 0.8
agentmem --db memory.db -n my-agent ingest ./docs            # .md/.txt/... рекурсивно, с чанкингом
agentmem --db memory.db -n my-agent search "как деплоить" -k 3
agentmem --db memory.db -n my-agent search "deploy" --filter team=infra --json
agentmem --db memory.db -n my-agent context "деплой"
agentmem --db memory.db stats
```

Переменные окружения: `AGENTMEM_DB`, `AGENTMEM_NAMESPACE`, `AGENTMEM_EMBEDDER` (`hashing`, `hashing:1024`, `st`, `st:<model>`, `openai`, `openai:<model>`).

## MCP-сервер (Claude Code / Claude Desktop)

```bash
pip install "agentmem[mcp] @ git+https://github.com/shubandaniil-beep/agent-rag-memory.git"
claude mcp add agentmem -e AGENTMEM_DB=$HOME/.agentmem/memory.db -e AGENTMEM_NAMESPACE=me -- agentmem-mcp
```

Или в `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "agentmem": {
      "command": "agentmem-mcp",
      "env": { "AGENTMEM_DB": "/Users/me/.agentmem/memory.db", "AGENTMEM_EMBEDDER": "hashing" }
    }
  }
}
```

## Эмбеддеры

| Эмбеддер | Когда использовать |
|---|---|
| `HashingEmbedder()` (по умолчанию) | тесты, офлайн, прототип. Лексический: ловит общие слова и формы слов, но **не синонимы** |
| `SentenceTransformerEmbedder()` | локально, бесплатно, мультиязычная модель `paraphrase-multilingual-MiniLM-L12-v2` (384d) |
| `OpenAIEmbedder("text-embedding-3-small")` | API; `base_url=` для Ollama/vLLM; `dim=` для нестандартных моделей |
| `CallableEmbedder(fn, dim, name)` | любой другой провайдер (Voyage, Cohere, ...) |

Имя и размерность эмбеддера записываются в БД. Открыть базу другим эмбеддером нельзя (`EmbedderMismatchError`) — вектора несовместимы, нужна переиндексация в новую БД.

## Устройство и ограничения

- Хранилище: таблица `memories` (текст, метаданные JSON, float32-вектор BLOB), виртуальная таблица `memories_fts` (FTS5, `unicode61`), синхронизация триггерами. WAL-режим, потокобезопасно (общий lock).
- Векторный поиск — brute-force по матрице numpy, матрица кешируется до следующей записи. Комфортно до ~100k записей на неймспейс; дальше стоит подключить ANN-индекс (sqlite-vec, FAISS, pgvector) — интерфейс `SQLiteStore.vector_search` для этого изолирован.
- BM25-запрос строится из слов запроса с грубым префиксным стеммингом (`памяти` → `памя*`), спецсимволы FTS экранируются — пользовательский ввод не ломает запрос.

## Лицензия

MIT
