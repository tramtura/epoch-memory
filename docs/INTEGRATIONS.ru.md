# Интеграция `epoch-memory` с RAG, вики и другими видами памяти

> [English version (docs/INTEGRATIONS.md)](INTEGRATIONS.md) · [Назад к README.ru.md](../README.ru.md)

`epoch-memory` — это **не замена** корпоративному RAG-конвейеру, Git-вики, векторной базе (`Qdrant`, `pgvector`, `Weaviate`, `Milvus`, `Elasticsearch`) или графу знаний (`Neo4j`).

Это **рабочий и эпизодический слой (`L3 / L4 / L5`)** по аналогии с человеческой памятью — он органично встаёт **перед или рядом** с долгосрочной семантической базой знаний (`L6`), процедурными навыками и живыми SQL/ERP-источниками.

---

## 1. Карта видов памяти: где место `epoch-memory`

| Вид памяти | Аналогия у человека | Типичное хранилище | Роль в системе |
|---|---|---|---|
| **Рабочая память (`L3/L5`)** | Активное внимание + черновик + «закладки» | **`EpochRefoldContextEngine`** (карточки `C-NNN` + доска фактов `L5`) | Держит рабочий контекст компактным, выгружает старые тяжёлые логи/RAG-чанки без потери доступа к оригиналу, защищает последние реплики |
| **Эпизодическая память (`L4`)** | «Гиппокамп» (недавние решения, поправки, «на чём остановились») | **`HippoGraphStore`** (битемпоральный SQLite + BM25 + Entity-PPR + опц. векторы) | Быстрый межсессионный вызов меняющихся решений, предпочтений и поправок (`superseded_by`) с событийным забыванием |
| **Семантический архив (`L6`)** | Энциклопедии, регламенты, справочники | **Внешний RAG / Wiki** (`pgvector`, `Qdrant`, `Weaviate`, `Elasticsearch`, Git-Wiki, Obsidian, Confluence) | Стабильные большие документы, инструкции, кодовые базы, корпоративная вики |
| **Процедурная память** | Навыки, алгоритмы и чек-листы | **Скиллы / промпты / инструменты** (`SKILL.md`, SOP, MCP-инструменты) | Как выполнять типовые операции и дисциплина работы с инструментами |
| **Оперативное состояние** | Учётные системы и телеметрия | **SQL / ERP / CRM / API** (PostgreSQL, 1C, Jira, GitHub) | Живые цифры, заказы, тикеты — всегда запрашиваются напрямую, не кэшируются текстом |

**Главное правило разделения:**
- **Стабильные большие документы и регламенты** хранятся в вашем существующем **RAG / Wiki (`L6`)**.
- **Быстро меняющиеся решения, поправки пользователя, статус задач и локальные договорённости** пишутся в **`HippoGraph L4`** — правка вступает в силу *мгновенно* через `superseded_by`, не дожидаясь переиндексации RAG!

---

## 2. Паттерн A: Композитная память (`HippoGraph L4` + существующий RAG / Wiki)

Можно объединить `HippoGraphStore` с любым существующим RAG (`Qdrant`, `pgvector`, `LlamaIndex`, `LangChain`) или Git-вики в едином композитном провайдере:
1. **Приоритет в `prefetch` (`L4` первым, `L6` вторым):** факты из `HippoGraph` подставляются *выше* выдачи RAG/Wiki — тогда свежая оперативная поправка («перенесли стенд на порт 8443») сразу перекрывает устаревший абзац в прошломесячной документации.
2. **Раздельные группы инструментов:** `hippo_*` отвечают за эпизодическую память и поправки, а `rag_search` / `wiki_read` — за глубокий поиск по архиву.

```python
from epoch_memory import MemorySession

class CompositeMemoryProvider:
    """Связка epoch-memory (L3/L4/L5) с существующим RAG / Wiki (L6)."""

    def __init__(self, data_dir: str, session_id: str, rag_client) -> None:
        self.epoch = MemorySession(data_dir, session_id=session_id)
        self.rag = rag_client  # клиент Qdrant / pgvector / LlamaIndex / Git-Wiki

    def system_prompt_addition(self) -> str:
        # Замораживается один раз на старте сессии (безопасно для KV-кэша)
        return (
            self.epoch.system_prompt_addition()
            + "\n- Используй `rag_search` для больших документов и регламентов; "
            "`hippo_remember` / `hippo_supersede` — для оперативных решений и поправок."
        )

    def dual_prefetch(self, user_query: str) -> str:
        blocks = []
        # 1. Сначала эпизодическая память L4 (перекрывает устаревшее в архиве)
        l4_block = self.epoch.prefetch(user_query)
        if l4_block:
            blocks.append(l4_block)
        # 2. Затем существующий RAG / Wiki (в жёстком лимите символов)
        rag_hits = self.rag.search(user_query, top_k=3)
        if rag_hits:
            lines = ["## База знаний (RAG / Wiki)"]
            for hit in rag_hits:
                lines.append(f"- [{hit.source}] {hit.text[:280]}")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)
```

---

## 3. Паттерн B: `Epoch-ReFold` как ускоритель существующего RAG

Типичная болезнь агентского RAG — **раздувание контекста прошлыми выдачами**: на 1-м ходе агент дёрнул `rag_search` и получил 20K токенов чанков, на 3-м — ещё 25K, а к 8-му ходу окно забито мёртвыми фрагментами от прошлых подзадач.

**Как `Epoch-ReFold` решает это из коробки:**
- **Tier 1 (`prune_tool_results_only`)** автоматически находит тяжёлые прошлые `role="tool"` (включая ответы `rag_search` / `vector_query` / `read_file`) из завершённых ходов и заменяет их компактной заглушкой:
  ```text
  [Evicted to card C-004 | rag_search("billing retries") | 18420 chars — call reload_card("C-004") if you need the exact raw output]
  ```
- Рассуждения модели и все сообщения пользователя остаются на месте, расход токенов падает в **2–3 раза**, а если позже понадобится точная цитата или таблица из старого RAG-ответа — агент вызывает `reload_card("C-004")`.
- Можно подключить **только `EpochRefoldContextEngine`** в существующий стек на LangGraph / LlamaIndex / Mem0 / Zep вообще без `HippoGraphStore`:

```python
from epoch_memory import EpochRefoldContextEngine

ctx = EpochRefoldContextEngine(
    context_length=128_000,
    soft_prune_tokens=45_000,
    proactive_prune_min_reclaim_tokens=15_000,
    card_min_chars=1200,
)
ctx.on_session_start("rag-session-42", data_home="~/.epoch-memory/rag-only")

# Перед каждым вызовом LLM:
pruned, n_pruned = ctx.prune_tool_results_only(messages, current_tokens=last_prompt_tokens)
if n_pruned:
    messages = pruned
if ctx.should_compress(last_prompt_tokens):
    messages = ctx.compress(messages, current_tokens=last_prompt_tokens)
else:
    warned = ctx.select_context(messages)
    if warned is not None:
        messages = warned
# После получения usage от провайдера:
# ctx.update_from_response({"prompt_tokens": usage.prompt_tokens})
```

---

## 4. Паттерн C: Подключение существующего сервиса эмбеддингов (`ResilientEmbedder`)

`HippoGraphStore` работает на 100% офлайн без сторонних сервисов (`FTS5/BM25` + `Entity-PPR`), но легко подключается к **любому OpenAI-совместимому `/v1/embeddings`**:
- **Ollama** (`http://127.0.0.1:11434/v1/embeddings`)
- **vLLM / SGLang / llama.cpp server** (`http://127.0.0.1:8000/v1/embeddings`)
- **Hugging Face TEI** (`http://127.0.0.1:8080/v1/embeddings`)
- **OpenAI / LiteLLM / OpenRouter proxy**

```python
from epoch_memory import MemorySession

with MemorySession(
    "~/.epoch-memory/with-vectors",
    session_id="s1",
    embed_url="http://127.0.0.1:11434/v1/embeddings",
    embed_model="nomic-embed-text",   # обязательно для OpenAI / Ollama / OpenRouter
    embed_api_key="",                 # опциональный Bearer-токен (или env EPOCH_MEMORY_EMBED_API_KEY)
    embed_live_timeout=2.5,           # явные hippo_remember / hippo_search
    prefetch_embed_timeout=0.25,      # жёсткий лимит для фонового prefetch
) as mem:
    ...
```

**Гарантия fail-open:** если сервис эмбеддингов перезапустился, завис или вернул ошибку, `ResilientEmbedder` включает circuit-breaker (`cooldown_sec=30.0`), мгновенно отдаёт нулевой вектор, а `HippoGraphStore` бесшовно перераспределяет веса с `(0.35 dense, 0.35 BM25, 0.30 PPR)` на `(0.60 BM25, 0.40 PPR)` — агент не зависает и не падает.

---

## 5. Паттерн D: Автономный `HippoGraphStore` (если сжатие контекста уже есть в харнесе)

Если ваш харнес сам управляет контекстным окном (например, Claude Code, Codex CLI, встроенное сжатие OpenCode или собственное скользящее окно), можно использовать **только `HippoGraphStore`** напрямую в Python или через `epoch-memory-mcp --no-context-tools`:

```python
from epoch_memory import HippoGraphStore

store = HippoGraphStore("~/.epoch-memory/solo/hippograph.db")
store.remember(
    "Миграции БД на продакшене запускать строго с --lock-timeout=5s.",
    slot_id="ops.db.migration_policy",
    category="decision",
    evidence=["postmortem-2026-04.md"],
)

hits = store.search("правила миграции бд lock timeout", limit=5)
# Сдвигать событийные часы строго на живых интерактивных ходах:
store.advance_turn_tick(1)
store.close()
```

Или запуск MCP-сервера только с L4-инструментами (`hippo_search`, `hippo_read`, `hippo_remember`, `hippo_supersede`):
```bash
epoch-memory-mcp --data-dir ~/.epoch-memory/solo --no-context-tools
```

---

## 6. Сравнение с другими системами памяти

| Свойство | Обычный векторный RAG (`Qdrant`/`pgvector`) | `Mem0` / `Zep` / `Graphiti` | `epoch-memory` |
|---|---|---|---|
| **Лучше всего подходит для** | Больших статических корпусов документов | Серверной профильной и графовой памяти | Локальной эпизодической памяти (`L4`) + вытеснения контекста (`L3/L5`) |
| **Обязательные зависимости** | Векторная БД + эмбеддер + чанкер | Внешняя БД + вызовы LLM на извлечение | **Ноль** (Python 3.10+ stdlib + SQLite FTS5) |
| **Вызовы LLM при сжатии / записи** | Часто нужны для суммаризации | Да (экстракция / обновление графа) | **Ноль** (детерминированный Tier 1/2, агент сам пишет через инструменты) |
| **Механизм забывания** | Нет или календарный TTL | Настенные часы / timestamps | **Интерактивные тики + доменная интерференция** (`0` потерь при простое/переводе часов) |
| **Выгрузка прошлых логов в карточки `C-NNN`** | Нет | Нет | **Да** (`Epoch-ReFold` Tier 1 + анти-лоботомический мост Tier 2) |
| **Работает поверх других систем?** | — | — | **Да — спроектирован именно для стыковки с RAG / Wiki / SQL** |
