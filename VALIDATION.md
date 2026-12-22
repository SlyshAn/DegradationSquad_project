# Валидация инструментов Куратора

## Цель валидации

Проверить, можно ли доверять автоматической системе проверки эквивалентности (NLI + LLM-judge на базе GigaChat) при массовой генерации мутаций.

**Метрика успеха:** Cohen's κ ≥ 0.7 (substantial agreement) с ручной разметкой Куратора.

**Дополнительно:** посчитать **acceptance rate** мутатора (доля мутаций, принятых Куратором как эквивалентные) — это метрика качества генератора шума.

---

## Данные для валидации

- **Датасет 1:** `data/calibration/manual_mutations.jsonl` — 20 мутаций (по 2 на каждую из первых 10 задач HotpotQA). Покрытие типов: `paraphrase`, `reorder`, `antonym`, `missing_condition`, `entity_change`.
- **Датасет 2:** `data/calibration/mutations_with_manual_verdicts.jsonl` — 45 калибровочных мутаций (KP3). Покрытие типов: `typo`, `paraphrase`, `missing_condition`.
- **Объединённый файл:** `data/calibration/combined_manual.jsonl` — 65 мутаций (20 + 45).
- **Разметка:** выполнена участником A (Куратор) вручную на основе `RUBRIC.md`.

---

## Архитектура пайплайна проверки

Для экономии ресурсов используется двухуровневая система:

1. **NLI** (`MoritzLaurer/DeBERTa-v3-base-mnli`): быстрая проверка в оба направления. Если уверенность высокая — вердикт выносится без LLM.
2. **LLM-judge** (`GigaChat-2-Pro`): подключается только для пограничных случаев, когда NLI не уверен (вероятность entailment в диапазоне 0.3–0.7).

**Скрипты:**
- `scripts/nli_judge.py` — NLI-проверка.
- `scripts/llm_judge.py` — LLM-судья (промпт с правилами: опечатки, mixed_language, missing_condition, contradiction vs uncertainty).
- `scripts/run_calibration.py` — калибровка (сравнение с ручной разметкой, κ).
- `scripts/check_mutator_kp3.py` — проверка мутаций KP3 (acceptance rate).

---

## Результаты калибровки (v0.1 — первичная)

- **Выборка:** 20 мутаций (`manual_mutations.jsonl`).
- **Согласие (Accuracy):** 18 из 20 (90.0%).
- **Cohen's κ:** 0.900.
- **Статус:** успешно (κ ≥ 0.7).

### Таблица расхождений (v0.1)

| Task ID | Тип мутации | Ручной вердикт | Вердикт системы | Метод | Причина расхождения |
|---|---|---|---|---|---|
| `hp_003` | `paraphrase` | equivalent | rejected | `llm_gigachat_error` | Технический сбой API (таймаут / сбой парсинга JSON). Требуется повторный прогон. |
| `hp_008` | `antonym` | rejected | equivalent | `llm_gigachat` | Семантическая ошибка LLM. Модель не заметила, что замена «older» на «younger» меняет правильный ответ. |

### Выводы и ограничения (v0.1)

- NLI + GigaChat показали высокую надёжность (90% согласия). Система готова к использованию в пайплайне Мутатора.
- **Слабое место — антонимы (сравнения).** GigaChat склонен считать вопросы «Кто старше?» и «Кто младше?» эквивалентными, так как они оба про возраст.
- **Решение:** добавить в промпт LLM-judge явное правило: «Если мутация меняет направление сравнения (больше/меньше, старше/младше), ответ меняется — мутация НЕ эквивалентна».
- **Технические сбои.** Скрипт должен корректно обрабатывать таймауты GigaChat и делать retry (повторные попытки), чтобы технические ошибки не искажали метрики.

---

## Результаты калибровки (v1 — расширенная)

- **Выборка:** 61 мутация (65 объединённых минус 4 borderline).
- **Cohen's κ = 0.716** (Substantial).
- **Расхождения:** 11 случаев.
- **Основные причины расхождений:**
  1. Судья слишком строг к опечаткам (6 случаев) — чинится уточнением промпта.
  2. Судья слишком мягок к удалению ключевых сущностей (2 случая) — чинится уточнением промпта.
  3. Судья не умеет возвращать `borderline` (4 случая) — ограничение методологии, компенсируется ручной разметкой.

**Что было исправлено после v1:**
- В промпт `llm_judge.py` добавлены правила: опечатки в 1–2 символа — equivalent; удаление ключевой сущности — rejected; перевод на другой язык — rejected; mixed_language — шум (equivalent); contradiction vs uncertainty — разные вещи.
- В `RUBRIC.md` добавлены разделы 7–9 (опечатки, артефакты генерации, пропуск условий).

---

## Результаты калибровки (финальная версия)

- **Всего размечено вручную:** 65 мутаций (20 из `manual_mutations.jsonl` + 45 из `mutations_with_manual_verdicts.jsonl`).
- **Исключено из κ:** 4 borderline-случая.
- **Cohen's κ = 0.855** (Almost perfect, по шкале Landis & Koch).
- **Согласие:** 57 из 61 случаев (93.4%).

### Интерпретация

Автоматический судья (NLI + GigaChat) показал высокую степень согласия с ручной разметкой. Это позволяет доверять его вердиктам при массовой генерации мутаций (без ручной проверки каждой).

### Оставшиеся расхождения (4 случая)

| `mutation_id` | Тип | Ручной вердикт | Вердикт системы | Причина |
|---|---|---|---|---|
| `cal_hp_004_miss_01` | `missing_condition` | equivalent | rejected | Пограничный случай (удаление `New York`), судья строже человека |
| `cal_hp_005_typo_01` | `typo` | equivalent | rejected | Опечатка `labum` не распознана судьей как безобидная |
| `cal_hp_006_miss_01` | `missing_condition` | rejected | equivalent | Судья проигнорировал комментарий в скобках (баг промпта) |
| `cal_hp_007_miss_01` | `missing_condition` | rejected | equivalent | Спорный случай (удаление `Lewiston`), требует обсуждения |

### Borderline-случаи (4, исключены из κ)

| `mutation_id` | Тип | Ручной вердикт | Вердикт системы | Комментарий |
|---|---|---|---|---|
| `cal_hp_008_typo_01` | `typo` | borderline | equivalent | Опечатка в имени собственном (`Tery` → `Terry`) |
| `cal_hp_008_miss_01` | `missing_condition` | borderline | equivalent | Удалено имя (`Terry`), осталась фамилия (`Richardson`) |
| `cal_hp_011_miss_01` | `missing_condition` | borderline | equivalent | Грамматический артефакт (`in ?`) |
| `cal_hp_012_miss_01` | `missing_condition` | borderline | equivalent | Удалено `New York` (уточнение, сужающее круг) |

### Известные ограничения

- Судья не поддерживает категорию `borderline`.
- На опечатках в 2+ символа может быть излишне строгим.
- Может игнорировать комментарии в скобках (требуется пост-проверка).

---

## Acceptance rate (качество мутатора, KP3)

**Где считается:** `scripts/check_mutator_kp3.py` (по вердиктам судьи на `mutations_kp3_full.jsonl`).

**Формула:** `equivalent / (число мутаций с expected_equivalence=true)`.

- **Всего проверено:** 247 мутаций KP3.
- **6 типов с `expected_equivalence=true`:** 202 мутации.
  - `equivalent`: **176** (87.1%).
  - `rejected`: 26 (12.9%).
- **`contradiction` (`expected_equivalence=false`):** 45 мутаций.
  - `rejected` (ожидаемо): 11.
  - `equivalent` (подозрительно — часть `uncertainty`): 34.

**Acceptance rate = 176 / 202 = 87.1%** — выше порога 70%.

**Интерпретация:** Мутатор генерирует качественные мутации (87.1% проходят проверку Куратора с первого раза). `contradiction` требует доработки — часть мутаций оказалась `uncertainty` («Or maybe they're twins»), а не настоящими противоречиями. Мутатор перегенерировал v2 (`mutations_kp3_contradictions_v2.jsonl`).

**Где зафиксировано:** `VALIDATION.md` (этот файл), `LIMITATIONS.md` (раздел 2.1). В `metrics_*.json` acceptance rate **нет** — это метрика инструмента (качество мутатора), а не метрика результата (robustness-профиль).

---

## Связь с метриками результата

| Метрика инструмента | Значение | Где зафиксировано |
|---|---|---|
| Cohen's κ (качество судьи) | **0.855** | `VALIDATION.md` (этот файл) |
| Acceptance rate (качество мутатора) | **87.1%** (176/202) | `VALIDATION.md`, `LIMITATIONS.md` |
| Coverage (покрытие комбинаций) | **85.7%** (18/21) | `metrics_langgraph.json`, `metrics_zeroshot.json` |
| Robustness score (langgraph) | **0.966** | `metrics_langgraph.json` |
| Robustness score (zero_shot) | **0.778** | `metrics_zeroshot.json` |
| Worst-case (langgraph) | `paraphrase hard` (0.25) | `metrics_langgraph.json` |
| Worst-case (zero_shot) | `missing_condition easy` (1.0) | `metrics_zeroshot.json` |

**Логика:** метрики инструмента (κ, acceptance rate, coverage) показывают, **можно ли доверять стенду**. Метрики результата (robustness, worst-case) показывают, **что узнали об агенте**. Без первых вторые не имеют смысла.

---

## Как воспроизвести

```bash
# 1. Калибровка (κ)
python scripts/run_calibration.py

# 2. Проверка мутаций KP3 (acceptance rate)
python scripts/check_mutator_kp3.py

# 3. Метрики результата (langgraph)
python scripts/run_analysis.py --format jsonl \
  --baseline data/logs/baseline.jsonl \
  --logs data/logs/mutated.jsonl \
  --target-agent langgraph \
  --metrics-json reports/metrics_langgraph.json \
  --out reports/robustness_profile_langgraph.md \
  --feedback-json reports/feedback_to_mutator_langgraph.json

# 4. Метрики результата (zero_shot)
python scripts/run_analysis.py --format jsonl \
  --baseline data/logs/zeroshot_baseline.jsonl \
  --logs data/logs/zeroshot_mutated.jsonl \
  --target-agent zero_shot \
  --metrics-json reports/metrics_zeroshot.json \
  --out reports/robustness_profile_zeroshot.md \
  --feedback-json reports/feedback_to_mutator_zeroshot.json