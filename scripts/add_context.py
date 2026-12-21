import json
from pathlib import Path

RAW_FILE = "data/clean/v0.1.jsonl"            # сырой HotpotQA с context
ENRICHED_FILE = "data/clean/v0.1_enriched.jsonl"  # обогащённый (без context)
OUTPUT_FILE = "data/clean/v0.1_enriched_with_context.jsonl"


def extract_context(entry: dict) -> str:
    """
    HotpotQA хранит context как:
    {"title": ["Title1", "Title2"], "sentences": [["s1", "s2"], ["s3", "s4"]]}
    Возвращаем строку: "[Title1]: s1 s2.\n\n[Title2]: s3 s4."
    """
    ctx = entry.get("context", {})
    titles = ctx.get("title", [])
    sentences_list = ctx.get("sentences", [])

    paragraphs = []
    for title, sentences in zip(titles, sentences_list):
        if isinstance(sentences, list):
            text = " ".join(sentences)
        else:
            text = str(sentences)
        paragraphs.append(f"[{title}]: {text}")

    return "\n\n".join(paragraphs)


def main():
    if not Path(RAW_FILE).exists():
        raise SystemExit(f"Не найден сырой файл: {RAW_FILE}")
    if not Path(ENRICHED_FILE).exists():
        raise SystemExit(f"Не найден обогащённый файл: {ENRICHED_FILE}")

    # 1. Загружаем контексты из сырого HotpotQA (ключ — текст вопроса)
    print(f"Читаю {RAW_FILE}...")
    context_by_question = {}
    with open(RAW_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            entry = json.loads(line)
            q = entry.get("question", "").strip()
            if q:
                context_by_question[q] = extract_context(entry)

    print(f"Загружено {len(context_by_question)} контекстов.")

    # 2. Обогащаем v0.1_enriched.jsonl, добавляя context
    print(f"Читаю {ENRICHED_FILE}...")
    rows = []
    matched = 0
    unmatched = 0

    with open(ENRICHED_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            question = row.get("input", "").strip()
            context = context_by_question.get(question, "")

            if context:
                row["context"] = context
                matched += 1
            else:
                row["context"] = ""
                unmatched += 1
                print(f"  [WARN] Не найден контекст для task_id={row.get('task_id')}")

            # Убираем legacy-поле context_docs=None
            if "context_docs" in row and row["context_docs"] is None:
                del row["context_docs"]

            rows.append(row)

    # 3. Сохраняем
    Path(OUTPUT_FILE).parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\nГотово! Сохранено в {OUTPUT_FILE}")
    print(f"  - С контекстом: {matched}")
    print(f"  - Без контекста: {unmatched}")


if __name__ == "__main__":
    main()