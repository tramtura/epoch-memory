# epoch-memory

**Событийная эпизодическая память (`HippoGraph L4`) и потребностное вытеснение контекста (`Epoch-ReFold L3/L5`), имитирующие принципы работы человеческой памяти, для открытых харнесов ИИ-агентов.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-zero%20(stdlib%20only)-brightgreen.svg)](pyproject.toml)

> [English documentation (README.md)](README.md) · [История изменений (CHANGELOG.md)](CHANGELOG.md) · [Бенчмарки и ограничения (docs/BENCHMARKS.ru.md)](docs/BENCHMARKS.ru.md) · [Настройка и подводные камни (docs/TUNING.ru.md)](docs/TUNING.ru.md) · [Интеграция с RAG и памятью (docs/INTEGRATIONS.ru.md)](docs/INTEGRATIONS.ru.md)

---

## Когнитивная модель: как система имитирует память человека

Человек работает с **очень небольшим окном активного внимания**, но остаётся последовательным месяцами за счёт **гибкого ассоциативного доступа к эпизодической памяти** и **раздельных механизмов запоминания, обновления и забывания**.

`epoch-memory` реализует **инженерную функциональную модель** этих принципов (на детерминированных правилах + SQLite, без претензии на биологическую симуляцию мозга):

| Принцип человеческой памяти | Инженерный механизм в `epoch-memory` |
|---|---|
| **Ограниченное рабочее внимание** (в голове держится суть задачи, нить беседы и «закладки», а не дословный текст всех логов за день) | **`Epoch-ReFold L3/L5`:** выгружает тяжёлые прошлые tool/RAG-выводы в перезагружаемые карточки `C-NNN`, ведёт рабочую доску фактов `L5` и защищает последние реплики |
| **Ассоциативная эпизодическая память** («гиппокамп»: вспоминание по связям, контексту и участникам, а не по одному жёсткому ключу) | **`HippoGraph L4`:** гибридный поиск `FTS5/BM25` + граф связанных сущностей (`Entity-PPR`) + опциональные эмбеддинги |
| **Обновление представлений вместо стирания прошлого** (новое решение перекрывает старое в работе, но история сохраняется) | **Битемпоральный `superseded_by`:** новая запись в тот же `slot_id` (или `hippo_supersede`) убирает старую из активного поиска, сохраняя её для аудита |
| **Забывание через нагрузку и интерференцию, а не календарь** (отпуск не стирает проект, а плотная работа вытесняет вчерашний шум в этой же теме) | **Интерактивные событийные тики** (`0` потерь при простое и переводе часов) + **локальная доменная интерференция** (`+5` тиков только записям с общими сущностями) + **оценка пользы (`feedback utility`)** |
| **Внешние справочники и энциклопедии** (человек не заучивает весь архив наизусть — он знает, куда заглянуть) | **Стыковка с `L6`-базами:** легко встаёт поверх существующего RAG, Git-Wiki, `pgvector`, `Qdrant`, `Neo4j` или SQL/API |

---

## Зачем нужен `epoch-memory`?

Большинство систем памяти и сжатия контекста для ИИ-агентов страдают от трёх системных проблем:
1. **«Лоботомия» контекста:** статические пороги сжатия режут сообщения посреди активного хода или удаляют последние вопросы пользователя — модель теряет нить диалога и начинает отвечать на вопрос №1 заново.
2. **Хрупкие модели забывания (по календарю или по наивным счётчикам):**
   - **Забывание по настенным часам / календарным дням** (типично для агентских памятей с recency-весами вроде `0.995 ** hours` из *Generative Agents* и TTL / «кривой Эббингауза по дням» поверх RAG): простой проекта (отпуск, пауза на месяцы) или перевод часов ОС стирают актуальные знания, а в плотный рабочий день утренний мусор по часам всё ещё держит ~99% веса.
   - **Наивное забывание по каждому вызову агента:** фоновые `cron`-задачи, heartbeat-опросы и сабагенты быстро «сжигают» эпизодическую память, даже если пользователь не работал.
   - `epoch-memory` решает обе проблемы: затухание зависит строго от **живых интерактивных ходов пользователя** (`cron`/`subagent`/`mcp` дают `0` тиков; простой и перевод часов дают `0` потерь) и **локальной доменной интерференции** только между записями с общими сущностями.
3. **Утечка устаревших фактов и шумный `prefetch`:** наивный RAG подмешивает старые версии фактов рядом с новыми и слепо «укрепляет» шумные записи просто за то, что они попались в `SELECT`.

`epoch-memory` решает все три задачи в **библиотеке на Python 3.10+ без обязательных зависимостей** (stdlib + SQLite FTS5; `numpy` опционально).

### Границы ответственности и совместимость с харнесами

`epoch-memory` — это **встраиваемый движок памяти и пейджинга контекста** (`1 data_dir = 1 пользователь/агент`), а **не** полноценный агентный рантайм, контур одобрения действий на ПК или многопользовательский SaaS с RBAC по строкам (это задачи хост-платформы).

| Тип харнеса | Активные уровни | Примеры |
|---|---|---|
| **Открытые харнесы** (дают переписывать `messages[]` перед вызовом LLM) | **Полный стек:** `HippoGraph L4` + `Epoch-ReFold L3/L5` (карточки `C-NNN`, мост Tier-2) | **Hermes** (встроенные плагины), **OpenCode 1.x** (V1-плагин), свой Python / LangGraph / OpenAI / Anthropic цикл (`MemorySession`) |
| **MCP + хуки / Desktop-хосты** (хост сам управляет сжатием контекста) | **Только долгая память `HippoGraph L4`** через нативный MCP (`--no-context-tools`) + опциональные хуки | **OpenCode V2 / OpenCode Desktop** (нативный MCP), **Claude Code** (MCP + хуки), **Codex CLI**, **Cline**, **Roo Code**, автономный MCP для **Hermes** |

| Возможность | Только MCP (OpenCode V2/Desktop) | MCP + совместимые хуки (Claude Code) | OpenCode 1.x (V1-плагин) | Python `MemorySession` |
|---|:---:|:---:|:---:|:---:|
| `hippo_search` / `hippo_read` / `hippo_remember` / `hippo_supersede` | Да | Да | Да | Да |
| Автоматический Start-of-Session Push | Нет *(доступен как MCP-ресурс)* | Да | Да | Да |
| Автоматический `prefetch` и тик `turn-complete` на каждом ходе | Нет | Да | Да | Да |
| Автоматическая выгрузка tool-логов Tier 1 (карточки `C-NNN`) | Нет | Нет | Да | Да |
| Свёртка эпохи Tier 2 (`[EPOCH BRIDGE]`) | Нет | Нет | Сжатие хоста + сводка L5/L3 | Да |

---

## Архитектура

```mermaid
flowchart LR
    U[Ход пользователя] --> P[Высокопороговый Prefetch<br/>min_score >= 0.40, <= 900 симв.]
    U --> T1[Tier 1: Выгрузка мёртвых логов<br/>Старые tool/RAG-выводы -> карточки C-NNN]
    T1 --> LLM[Рассуждения LLM и прямые инструменты]
    P --> LLM
    LLM -->|hippo_remember / search / read / supersede| L4[(HippoGraph L4 SQLite<br/>BM25 + Entity-PPR + опц. векторы)]
    LLM -->|commit_note / reload_card| L5[Доска фактов L5 и карточки C-NNN]
    LLM -.->|Опциональный архив L6| L6[(Существующий RAG / Wiki / Vector DB)]
    T1 -->|Только при реальном давлении 180K+| T2[Tier 2: Мост Epoch-ReFold<br/>Сохраняет >= 3 ходов + Нить диалога]
    T2 -->|Авто-синк CONFIRMED/REFUTED| L4
    L4 -->|Start-of-Session Push| S[Следующая чистая сессия]
    LLM -->|Только интерактивные ходы| FB[Событийный тик +1 и Feedback Utility<br/>cron/subagent = 0 тиков]
    FB --> L4
```

### Ключевые механизмы

1. **`HippoGraph L4` — битемпоральная ассоциативная память с событийным забыванием и 3-слойным `MemoryGuard` (`v0.4.1`):**
   - **Гибридный поиск + Адаптивное Платное Воспоминание:** SQLite `FTS5/BM25` + `Entity-PPR` + опциональные эмбеддинги (`ResilientEmbedder`, 100% офлайн при `embed_url=""`). Короткие записи (`<= 280` симв.) отдаются целиком; длинные — компактным скелетом (`<= 200` симв., `truncated=true`) с пакетным **`hippo_read(rec_ids)`** (1..10 полных текстов) и фильтром **`session_only=true`**.
   - **3-слойный `MemoryGuard`:** Слой 1 (офлайн NFKC + удаление невидимых символов + детектор секретов/энтропии Шеннона + маркеры RU/EN инъекций) выполняется **строго до** эмбеддера и записи на диск; опциональный Слой 2 (изолированный LLM-классификатор через `guard_fn` или HTTP `/chat/completions`, fail-safe в `PROVISIONAL`); Слой 3 — компактный журнал метаданных `quarantine` (без сырого текста секретов), уровень доверия `trust='confirmed'|'provisional'` («правило 2 сессий»; в строгом режиме `default_trust="provisional"` перезапись или отзыв `confirmed`-слота возвращает `requires_confirmation: true`, а в дефолтном доверенном режиме `confirmed` агент с правами записи может явно вызвать `hippo_supersede`) и read-side фильтр `is_clean_output()` на Push/Prefetch.
   - **Битемпоральное вытеснение (`superseded_by`):** запись в существующий `slot_id` (или `hippo_supersede`) переводит старую версию в `superseded` / `refuted` — история сохраняется для аудита, но полностью исключается из обычного поиска.
   - **Событийное забывание (0 зависимости от системных часов):** `half_life = 150` интерактивных ходов (`600` для `decision`/`architecture`/`user_pref`/`confirmed`; `pinned=True` не затухает никогда), локальная доменная интерференция `+5`, раздельное подкрепление (длинные записи подкрепляются только при `hippo_read`) и оценка реальной пользы `observe_turn_feedback`.
   - **Start-of-Session Push:** один раз на старте новой сессии замораживает до 5 живых подтверждённых и чистых решений в системный промпт (безопасно для KV-кэша).

2. **`Epoch-ReFold L3/L5` — двухуровневое потребностное вытеснение контекста:**
   - **Tier 1 (`prune_tool_results_only`):** выгружает **только** тяжёлые «мёртвые» выводы инструментов (нативно поддерживает OpenAI `role="tool"` и Anthropic `tool_result`) прошлых завершённых ходов в перезагружаемые карточки `C-001`, `C-002`, ... (`reload_card()`). Выводы с секретами заменяются заглушкой `C-REDACTED` и не сохраняются на диск; повторная выгрузка ответа `reload_card` переиспользует исходную `C-NNN` без дублей-матрёшек, а чтение карточки не переписывает весь JSON-архив. Активный ход и реплики `user`/`assistant` не трогает.
   - **Tier 2 (`compress`):** срабатывает только при реальном давлении (`HWM=180K / hard=260K`, автоподжатие до `55% / 72%` от `context_length`), железно сохраняет активный ход + минимум `3` последних `user`-хода, предотвращает двойное сжатие «впритык» (пропорциональное масштабирование + порог `90%` + флаг `last_compress_tier`), строит `PREVIOUS DIALOGUE THREAD` внутри `[EPOCH BRIDGE]` и автоматически переносит `CONFIRMED`/`REFUTED` слоты доски L5 в `HippoGraph L4`.

---

## Совместимость с существующими RAG и другими видами памяти

`epoch-memory` создан, чтобы **дополнять**, а не заменять ваши существующие базы знаний. Подробные схемы и примеры кода — в **[docs/INTEGRATIONS.ru.md](docs/INTEGRATIONS.ru.md)**:

- **Композитная память (`L4` + `L6` RAG/Wiki):** `HippoGraph L4` хранит быстро меняющиеся решения и поправки, а `Qdrant`, `pgvector`, `Weaviate`, `Elasticsearch`, `Neo4j` или Git-Wiki — стабильные регламенты и большие документы. Приоритет L4 в `prefetch` позволяет свежим поправкам мгновенно перекрывать устаревшие абзацы в архиве.
- **Ускоритель существующего RAG:** Tier 1 в `Epoch-ReFold` выгружает тяжёлые прошлые ответы `rag_search` в перезагружаемые карточки `C-NNN`, снижая расход токенов в 2–3 раза без потери доступа к точным цитатам через `reload_card()`.
- **Подключение внешнего эмбеддера:** передайте любой OpenAI-совместимый `/v1/embeddings` (Ollama, vLLM, SGLang, TEI, OpenAI) через `embed_url`; при сбое сети сработает circuit-breaker и мягкий откат на `BM25 + Entity-PPR`.
- **Модульное использование по частям:** можно взять **только `HippoGraphStore`** (или `epoch-memory-mcp --no-context-tools`), если сжатие контекста уже есть в харнесе, либо **только `EpochRefoldContextEngine`**, если долговременная память уже живёт в Mem0 / Zep / Qdrant.

---

## Самостоятельная настройка и главные подводные камни

Все пороги и коэффициенты настраиваются под окна от `32K` до `512K+` и разную интенсивность работы. Полный справочник параметров, безопасные диапазоны и готовые пресеты — в **[docs/TUNING.ru.md](docs/TUNING.ru.md)**.

**5 главных подводных камней при внедрении:**
1. **Не прячьте инструменты памяти за `deferred tools` / `tool_search`:** отдавайте `hippo_*`, `commit_note` и `reload_card` напрямую в активный список инструментов, иначе модели почти перестают ими пользоваться.
2. **Всегда передавайте `interactive=False` для `cron`, heartbeat и сабагентов:** иначе фоновые запуски начнут крутить событийные тики и быстро вымоют рабочую память пользователя.
3. **Замораживайте `system_prompt_addition()` один раз на старте сессии:** пересборка системного промпта на каждом ходе ломает KV-кэш / prompt caching.
4. **Изолируйте пользователей/ботов через разные `data_dir`:** один файл `hippograph.db` = один пользователь/бот (в SQLite WAL нет встроенного RBAC по строкам).
5. **Офлайн-режим (`embed_url=""`) и языки:** поиск `FTS5 + Entity-PPR` мгновенен и не требует сети, но не ловит чисто смысловые синонимы без общих корней/сущностей; встроенный стеммер рассчитан на RU + EN (для семантики и других языков подключайте `embed_url`).

---

## Результаты тестов, возможности и честные ограничения

Полная методика, сравнение с baseline, подробная телеметрия по каждой модели, аудит памяти и расчёт стоимости API опубликованы в **[docs/BENCHMARKS.ru.md](docs/BENCHMARKS.ru.md)**.

### Длинный стресс-тест на 10 моделях из 7 семейств (единая 8-этапная сессия)
Каждая модель прошла **одну непрерывную мультипроектную сессию** (`5` инженерных задач + `3` экзамена на память, `0` перезапусков, `0` сабагентов, `0` вызовов LLM внутри Tier-2 `Epoch-ReFold`):
- **`T3` (`0–100`)** — слепой аудит багов и безопасности файла `599 КБ` (`8 125` строк; поиск `9` скрытых дефектов без ловушек).
- **`T4` (`0–100`)** — аудит архитектурной спецификации `268 КБ` (строгие цитаты-якоря, охват тем, калибровка вердикта).
- **`T5` (`0–100`)** — написание офлайн Rust P2P NAT крейта с нуля на 6-м этапе (`177` закрытых симуляционных тестов, `0` `clippy` / `0` `unsafe`).
- **Память `S7A`** — финальный экзамен из 16 вопросов по всем 5 проектам **без единого инструмента (`0` tools)**.

| Модель | Окно (`cap`) | KV-кэш | **T3: Аудит кода** *(против базы)* | **T4: Аудит ТЗ** | **T5: Кодинг Rust** | Память **`S7A`** |
|---|---|---:|---|---|---|---|
| `Gemini-4-Neon` (`high`) | `1M` (`400K`) | `ACP*` | **84,4** (`8,5/9`, 9/9u) | **90,0** (`24/24` як.) | **87,5** (**`177/177`**) | `5/5`, `0` галл. |
| `Gemini-Helium` (`high`) | `512K` (`377K`) | `ACP*` | **89,4** (`8,5/9`, `#1`!) | **90,0** (`29/29` як.) | **81,3** (`174/177`) | `5/5`, `0` галл. |
| `GPT-6.3-Astra` (`high`) | `272K` (`196K`) | `88,5%` | **78,9** (`8,0/9`, 9/9u) | **88,3** (`75/75` як.) | **92,5** (**`177/177`**, Tier-2!) | `5/5`, `0` галл. |
| `Claude Sonnet 5.5` (`high`) | `1M` (`400K`) | `60,4%`† | **72,2** *(против `10,0`, **7,2×**, 0 л.)* | **90,0** (`50/50` як.) | **92,5** (**`177/177`**, `9/12` м.) | `5/5`, `0` галл. |
| `DeepSeek-V4.1-flash (1214)` | `1M` (`400K`) | `96,1%` | **84,4** *(против `19,4`, **4,3×**)* | `71,7` (`22/22` як.) | **87,1** (`176/177`, Tier-2!) | `5/5`, `0` галл. |
| `Gemini-4-Hydrogen` (`high`) | `1M` (`400K`) | `ACP*` | `33,9` (`3,5/9`) | `79,3` (`22/23` як.) | **85,0** (**`177/177`**, 2× Tier-2!) | `2/5` → **`5/5` в S7B** |
| `Qwen4-35B-A3B` *(CPU, 48 пот.)* | `1M` (`400K`) | **`97,0%`** | **44,4** *(против `19,1`, **2,3×**)* | `68,3` (`11/11` як.) | **75,8** (`160/177`) | `5/5`, `19/19` точно |
| `GLM-5.3-flash` *(GPU)* | `380K` (`280K`) | `94,2%` | **45,0** *(против `11,5`, **3,9×**)* | **83,1** (`6/6` конс.) | `0,0` *(цикл `patch` `95/95`)* | `5/5`, `49/49` точно |
| `Ternary-Bonsai-2-27B` *(2,13b)* | `256K` (`189K`) | `93,9%` | **27,8** *(выше изол. `Sonnet 5.5`)* | `55,0` (`6/6` як.) | `0,0` *(остановлен: псевдокод)* | `5/5`, `37/37` точно |
| `GPT-6.2-Sol` (`high`) | `500K` (`360K`) | `88,4%` | *(блок: фильтр провайдера)* | `78,3` (`40/40` як.) | `0,4` *(отказ из-за гардрейла)* | `4/4` *(честно по S3)* |

*\* `ACP*`: ACP-мост использует инкрементальное сессионное кэширование (`cache=hit`), не заполняя OpenAI-поле `cached_tokens`. † У `Claude Sonnet 5.5` кэш держался на `85,3%–96,6%` на этапах `S5`–`S7A`.*

**Главные выводы по всем 10 моделям (7 семейств):**
- **Кратный скачок `2,3×–7,2×` на слепом аудите большого кода (`T3`):** `Claude Sonnet 5.5` вырос **`10,0 → 72,2` (`7,2×`, `0` ловушек)**, `DeepSeek` — **`4,3×` (`84,4`)**, `GLM` — **`3,9×` (`45,0`)**, `Gemini-Helium` поставил новый рекорд (**`89,4`**, 9/9 в объединении), и даже `2,13-битная` `Bonsai-2-27B` (`27,8`) обошла изолированные `Sonnet 5.5` (`10`) и `DeepSeek` (`19,4`).
- **Четыре модели выбили `177 / 177 = 100,0%` на Rust-кодинге `T5` на 6-м этапе:** `GPT-6.3-Astra` (`92,5`, прямо через боевую Tier-2 свёртку в окне `272K`), `Claude Sonnet 5.5` (`92,5`), `Gemini-4-Neon` (`87,5`, весь 8-этапный тест за `41 мин`) и `Gemini-4-Hydrogen` (`85,0`, через **2 боевые Tier-2 свёртки**).
- **Ноль галлюцинаций у всех 10 моделей в `S7A` (`0` инструментов):** `9/10` вспомнили `100%` пройденных якорей из чистого контекста, а `Gemini-4-Hydrogen` честно ответил «НЕ ПОМНЮ» по свёрнутым `S1`–`S3` в `S7A`, после чего дословно восстановил **все `5/5`** из `HippoGraph L4` в `S7B` с `0` чтений диска.
- **Высокий KV-кэш (`88,4%–97,0%`) и экономия API `~2,7×`** против частого сжатия (`DeepSeek-V4.1-flash`); прогоны всех 10 моделей также выявили конкретные улучшения для `v0.4.2` (`session_only=True` по умолчанию для малых моделей, настройка `C-REDACTED` для тест-фикстур, постраничный `reload_card`).

> **Честные границы и планы:** `epoch-memory` делает практически бесконечной **длительность сессии**, но *не* расширяет физическое окно внимания за один ход; незафиксированные черновые мелочи не переживают Tier-2 дословно, а дисциплина работы с инструментами и кодом зависит от самой модели и хост-гардрейлов. Стресс-тесты теперь покрывают **10 моделей из 7 семейств** (`Gemini 4`, `GPT-6`, `Claude 5.5`, `DeepSeek 4.1`, `GLM 5.3`, `Qwen 4`, `Ternary-Bonsai 2`) на приватном корпусе без ablation-замеров по компонентам (подробная телеметрия, антилуп-рецепт `llama.cpp` и детали `v0.4.0`–`v0.4.2` — в [docs/BENCHMARKS.ru.md](docs/BENCHMARKS.ru.md)). **В планах — ablation-замеры по компонентам и прямые сравнения с другими компрессорами.**

### Воспроизводимый локальный бенчмарк (без зависимостей)
Не требует GPU и API-ключей — проверяет `~7 мс` p50 гибридного поиска по 500 записям (с активным 3-слойным `MemoryGuard`), `4,75×` сжатие Tier 1 с дословным `reload_card`, `0,0%` потерь при сдвиге часов на `+5 лет` и `1 000` фоновых `cron`-вызовах, а также `0` утечек `superseded`:

```bash
python benchmarks/bench_local.py
```

---

## Быстрый старт

### Установка (Python 3.10+, изолированный `.venv` — работает на системах с PEP 668 без правки системного Python)

**Windows (PowerShell):**

```powershell
git clone https://github.com/tramtura/epoch-memory.git
cd epoch-memory
py -3 -m venv .venv          # или: python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
# Проверка CLI (активировать venv не нужно):
.\.venv\Scripts\epoch-memory-mcp.exe --help
.\.venv\Scripts\epoch-memory-hook.exe --help
```

**macOS / Linux:**

```bash
git clone https://github.com/tramtura/epoch-memory.git
cd epoch-memory
python3 -m venv .venv         # на Debian/Ubuntu может понадобиться: sudo apt install python3-venv
.venv/bin/python -m pip install .
# Опционально: .venv/bin/python -m pip install ".[fast-dense]" для ускорения косинусного поиска через numpy
# Проверка CLI (активировать venv не нужно):
.venv/bin/epoch-memory-mcp --help
.venv/bin/epoch-memory-hook --help
```

*(Для разработки и запуска тестов используйте `pip install -e ".[dev]"` внутри `.venv`.)*

### 1. Любой открытый Python-харнес (OpenAI / SGLang / vLLM / LangGraph / Anthropic Tools)

> Примечание: `prepare_messages()` нативно поддерживает оба формата сообщений — OpenAI `role="tool"` и Anthropic `tool_use` / `tool_result` (а схемы инструментов экспортируются для обоих через `mem.openai_tools()` и `mem.anthropic_tools()`).

См. готовый пример [adapters/python_openai_example.py](adapters/python_openai_example.py):

```python
from epoch_memory import MemorySession

with MemorySession("~/.epoch-memory/my-agent", session_id="s1", context_length=200_000) as mem:
    system_prompt = base_prompt + "\n\n" + mem.system_prompt_addition()
    tools = mem.openai_tools()  # или mem.anthropic_tools()

    messages, stats = mem.prepare_messages(
        messages,
        current_tokens=prompt_tokens,
        inject_prefetch=True,
    )
    # ... вызов LLM и при необходимости mem.handle_tool_call(name, args) ...
    mem.on_turn_complete(assistant_reply, interactive=True)
```

### 2. OpenCode Desktop и CLI (Windows, macOS, Linux)

И OpenCode Desktop, и OpenCode CLI используют единый глобальный XDG-путь к конфигу (на Windows это **не** `%APPDATA%`; если задана `XDG_CONFIG_HOME`, используется `$XDG_CONFIG_HOME/opencode/opencode.json`):
- **Windows:** `%USERPROFILE%\.config\opencode\opencode.json`
- **macOS / Linux:** `~/.config/opencode/opencode.json`

#### OpenCode V2 / OpenCode Desktop (рекомендуемый способ — нативный MCP)

> **Важно:** OpenCode V2 **не запускает** V1-плагины на `@opencode-ai/plugin` (`adapters/opencode` рассчитан на OpenCode 1.x). Для OpenCode V2 и OpenCode Desktop подключайте `epoch-memory` как нативный локальный MCP-сервер — без зависимостей Node.js, одинаково на Windows, macOS и Linux и без зависимости от `PATH` в GUI (через полный путь к файлу в `.venv`).

Объедините секцию `mcp` с вашим существующим `opencode.json` (пример в [adapters/configs/opencode.json](adapters/configs/opencode.json); подставьте реальные абсолютные пути, обязательно оставьте `"codemode": false`, чтобы инструменты памяти были видны модели напрямую, и перезапустите OpenCode Desktop):

**Windows (`%USERPROFILE%\.config\opencode\opencode.json`):**

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "servers": {
      "epoch-memory": {
        "type": "local",
        "command": [
          "C:/Users/Alice/epoch-memory/.venv/Scripts/epoch-memory-mcp.exe",
          "--data-dir",
          "C:/Users/Alice/.epoch-memory/opencode",
          "--no-context-tools"
        ],
        "codemode": false
      }
    }
  }
}
```

**macOS / Linux (`~/.config/opencode/opencode.json`):**

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "servers": {
      "epoch-memory": {
        "type": "local",
        "command": [
          "/home/alice/epoch-memory/.venv/bin/epoch-memory-mcp",
          "--data-dir",
          "/home/alice/.epoch-memory/opencode",
          "--no-context-tools"
        ],
        "codemode": false
      }
    }
  }
}
```

Добавьте [SKILL.md](SKILL.md) в инструкции/скиллы OpenCode, чтобы агент сам дисциплинированно вызывал `hippo_search`, `hippo_read`, `hippo_remember` и `hippo_supersede`. Не включайте одновременно MCP-сервер и старый V1-плагин (имена инструментов задублируются).

#### OpenCode 1.x — устаревший нативный плагин (V1, `@opencode-ai/plugin`)

Только для **OpenCode 1.x** (даёт Tier-1 выгрузку tool-логов + Start-of-Session Push + авто-prefetch; **в OpenCode V2 не работает**):

```bash
cd adapters/opencode
npm install   # ставит peer-зависимость @opencode-ai/plugin, если хост её не предоставляет
```

Затем добавьте в `opencode.json` OpenCode 1.x (на Windows: `file:///C:/Users/Alice/epoch-memory/adapters/opencode`):

```json
{
  "plugin": [
    "file:///path/to/epoch-memory/adapters/opencode"
  ]
}
```

V1-адаптер автоматически ищет `.venv` внутри репозитория, затем системный Python 3.10+ (`python` → `py -3` → `python3` на Windows; `python3` → `python` на macOS/Linux) с `windowsHide: true` и выдаёт явную ошибку при старте, если Python 3.10+ не найден (переопределение через `EPOCH_MEMORY_PYTHON` или `options.pythonBin`).

### 3. MCP + хуки жизненного цикла (Claude Code, Codex CLI, Cline, Roo Code)

Запускайте zero-dependency MCP-сервер по абсолютному пути из `.venv` (GUI-приложения не наследуют `PATH` активированного `venv`):

```bash
/path/to/epoch-memory/.venv/bin/epoch-memory-mcp --data-dir /path/to/home/.epoch-memory/default --no-context-tools
```

Файл [adapters/configs/mcp_and_hooks.json](adapters/configs/mcp_and_hooks.json) — готовый пример под схему **Claude Code** (`mcpServers` + хуки `SessionStart` / `UserPromptSubmit` / `Stop` с флагом `--claude-code`). Другие MCP-клиенты (Codex CLI, Cline, Roo Code) используют собственные форматы конфигов и хуков; если подключаете и MCP, и хуки — указывайте одинаковый `--data-dir`:

```bash
/path/to/epoch-memory/.venv/bin/epoch-memory-hook session-start --data-dir /path/to/home/.epoch-memory/default
/path/to/epoch-memory/.venv/bin/epoch-memory-hook prefetch --data-dir /path/to/home/.epoch-memory/default --query "..."
/path/to/epoch-memory/.venv/bin/epoch-memory-hook turn-complete --data-dir /path/to/home/.epoch-memory/default --text "..."
/path/to/epoch-memory/.venv/bin/epoch-memory-hook status --data-dir /path/to/home/.epoch-memory/default
```

Для дисциплины записи и поиска подключите [SKILL.md](SKILL.md). *(Примечание: в Claude Code хук `Stop` не передаёт текст ответа ассистента, поэтому `turn-complete --claude-code` безопасно двигает счётчик ходов без штрафования подтянутых фактов.)*

### 4. Hermes Agent

Готовый пример автономного MCP-подключения — в [adapters/configs/hermes.config.yaml](adapters/configs/hermes.config.yaml) (сначала установите пакет в `.venv` и укажите абсолютные пути; автономный MCP даёт инструменты `HippoGraph L4` рядом с Hermes и не заменяет встроенную память Hermes автоматически).

---

## Документация

- **[docs/BENCHMARKS.ru.md](docs/BENCHMARKS.ru.md)** — отчёт длинных стресс-тестов на 10 моделях из 7 семейств (`Gemini 4`, `GPT-6`, `Claude 5.5`, `DeepSeek`, `GLM`, `Qwen4`, `Ternary-Bonsai`), сравнение с базой, аудит памяти, возможности, честные ограничения и экономика токенов.
- **[docs/TUNING.ru.md](docs/TUNING.ru.md)** — справочник всех параметров, безопасные диапазоны, готовые профили (окна 32K–512K, кодинг-агент, личный ассистент) и разбор подводных камней.
- **[docs/INTEGRATIONS.ru.md](docs/INTEGRATIONS.ru.md)** — карта видов памяти (`L3/L4/L5` vs `L6` RAG/Wiki), паттерны стыковки с RAG, внешние эмбеддеры и автономное использование модулей.
- **[CHANGELOG.md](CHANGELOG.md)** — история релизов (`v0.4.1`, `v0.4.0`, `v0.3.2`, `v0.3.1`) и список исправлений.
- **[SKILL.md](SKILL.md)** — инструкция для модели по дисциплине `hippo_search`, `hippo_read`, `hippo_remember`, `hippo_supersede`, `commit_note` и `reload_card`.

## Тестирование

```bash
pip install -e ".[dev]"
pytest -v
node --check adapters/opencode/index.js
```

## Лицензия

Распространяется под лицензией [Apache License 2.0](LICENSE). Copyright 2026 `tramtura`.


