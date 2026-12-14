# Журнал инцидентов: Мутатор (B)

Фиксируем случаи, когда Куратор/Аудитор/Аналитик поймал ошибку Мутатора.

## КП2: калибровка v1 (первые 15 мутаций)

| # | mutation_id | Тип | Что пошло не так | Решение |
|---|-------------|-----|------------------|---------|
| 1 | m_hp_002_typo_01 | typo | "alien species" → "lien species" — сломана ключевая сущность | Фильтр `is_protected_word`: не трогаем слова с заглавной (кроме первого) и числа |
| 2 | m_hp_004_typo_01 | typo | "Big Stone Gap" → "Big tone Gap" — изменено название фильма | Тот же фильтр + `keep_protected_entities` для LLM-мутаций |
| 3 | m_hp_000_miss_01 | missing_condition | "same nationality" → "same era" — изменился смысл вопроса | Ужесточён промпт + пост-проверка `keep_protected_entities` |
| 4 | m_hp_001_miss_01 | missing_condition | Удалено "Kiss and Tell" — вопрос стал неполным | Пост-проверка на сохранение заглавных токенов |
| 5 | m_hp_002_miss_01 | missing_condition | GigaChat добавил комментарий "(без указания...)" | `has_added_comments` + retry/fallback |

**Результат КП2:** acceptance rate вырос с 67% до ~87% (13/15 на калибровке v2).

## КП2 → КП3: фиксы после повторной калибровки

| # | mutation_id | Тип | Что пошло не так | Решение |
|---|-------------|-----|------------------|---------|
| 6 | m_hp_002_paraphrase_easy_01 | paraphrase | GigaChat перевёл вопрос на русский | Добавлена проверка `same_language` (соотношение кириллицы/латиницы) |
| 7 | m_hp_004_typo_easy_01 | typo | "Big Stone Gap" → "ig Stone Gap" — кавычка помешала защите | `apply_typo` учитывает quoted spans и не трогает слова внутри кавычек |
| 8 | m_hp_000_typo_easy_01 | typo | "nationality" → "ationality" — удалена первая буква | `mutate_word` не удаляет и не меняет первую букву (индексы с 1) |
| 9 | m_hp_004_missing_condition_easy_01 | missing_condition | Удалён "what" — вопрос стал yes/no | `CRITICAL_WORDS` защищает вопросительные слова |
| 10 | m_hp_002_missing_condition_easy_01 | missing_condition | Удалено "alien" — потеряно содержание | `missing_condition` переписан на JSON-подход: LLM возвращает точную подстроку, Python удаляет и проверяет |
| 11 | m_hp_000_missing_condition_easy_01 | missing_condition | Удалён "and" между именами — сломана грамматика | Запрет удаления союзов "and"/"or" |
| 12 | m_hp_004_missing_condition_easy_01 | missing_condition | Удалён предлог перед названием | Проверка `director/author/... "Title"` без предлога |

**Результат:** 13/15 на калибровке v2, все SKIP корректны.

## КП3: 7 типов шума + smoke-тест

| # | mutation_id | Тип | Что пошло не так | Решение |
|---|-------------|-----|------------------|---------|
| 13 | m_hp_001_order_change_easy_01 | order_change | "Kiss and Tell" → "Tell and Kiss" — сломан порядок внутри названия | `order_change` переписан на Python-своп только между multi-word именами через "and"; LLM не участвует |
| 14 | m_hp_000_redundancy_easy_01 | redundancy | LLM перефразировал вместо добавления филлеров | `redundancy` переписан на Python-only префикс из филлеров ("Basically, ...") |
| 15 | m_hp_001_mixed_language_easy_01 | mixed_language | GigaChat менял "Kiss and Tell" / "Corliss Archer" | `mixed_language` переписан на Python-вставку русских частиц в безопасные позиции (не внутри и не вокруг "X and Y") |
| 16 | m_hp_001_missing_condition_easy_01 | missing_condition | В вопросе нет необязательных деталей | Корректный SKIP — не трогаем |

**Smoke-тест КП3:** 12/14 мутаций, оба SKIP корректны (2 задачи × 7 типов × easy).

## КП3: полный прогон и адаптивный поиск

- Полный прогон: `data/mutated/mutations_kp3_full.jsonl`
- Адаптивный план: `data/mutated/adaptive_plan.json` (после фидбека Аналитика)
- Адаптивная партия: `data/mutated/mutations_kp3_adaptive.jsonl`

Статус: в работе.