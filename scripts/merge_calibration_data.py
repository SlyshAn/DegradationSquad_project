import json
import os

# Пути
DATASET_FILE = "data/clean/v0.1_enriched.jsonl"
MANUAL_FILE = "data/calibration/manual_mutations.jsonl"
CALIB_FILE = "data/calibration/mutations_with_manual_verdicts.jsonl"
OUTPUT_FILE = "data/calibration/combined_manual.jsonl"

# 1. Загружаем чистый датасет для поиска original по task_id
clean_tasks = {}
with open(DATASET_FILE, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            task = json.loads(line)
            clean_tasks[task["task_id"]] = task["input"]

combined = []

# 2. Обрабатываем manual_mutations.jsonl (формат 1)
print(f"Читаю {MANUAL_FILE}...")
with open(MANUAL_FILE, "r", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        m = json.loads(line)
        combined.append({
            "mutation_id": m.get("mutation_id", f"manual_{m['task_id']}"),
            "task_id": m["task_id"],
            "original": m["original"],
            "mutated": m["mutated"],
            "mutation_type": m.get("mutation_type", "unknown"),
            "manual_verdict": m["manual_verdict"],
            "source": "manual"
        })

# 3. Обрабатываем mutations_with_manual_verdicts.jsonl (формат 2)
print(f"Читаю {CALIB_FILE}...")
if not os.path.exists(CALIB_FILE):
    print(f"ОШИБКА: Файл {CALIB_FILE} не найден! Проверьте путь и имя.")
else:
    with open(CALIB_FILE, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            try:
                m = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"ОШИБКА JSON в строке {i+1}: {e}")
                continue
            task_id = m["task_id"]
            original = clean_tasks.get(task_id, "")
            if not original:
                print(f"ВНИМАНИЕ: task_id={task_id} не найден в датасете!")
            combined.append({
                "mutation_id": m["mutation_id"],
                "task_id": task_id,
                "original": original,
                "mutated": m["mutated_input"],
                "mutation_type": m.get("mutation_type", "unknown"),
                "manual_verdict": m["manual_verdict"],
                "source": "calibration"
            })

# 4. Сохраняем результат
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for m in combined:
        f.write(json.dumps(m, ensure_ascii=False) + "\n")

print(f"Готово! Объединено {len(combined)} мутаций в {OUTPUT_FILE}")
print(f"  - из manual_mutations: {sum(1 for x in combined if x['source']=='manual')}")
print(f"  - из calibration: {sum(1 for x in combined if x['source']=='calibration')}")