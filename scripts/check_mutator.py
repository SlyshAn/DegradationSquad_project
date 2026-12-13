import json
import os
import sys

# Добавляем папку scripts в пути, чтобы импорт работал корректно
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from llm_judge import check_equivalence_llm

# Пути к файлам (проверьте, что они совпадают с вашими)
INPUT_FILE = "data/mutated/mutations.jsonl"  # Файл от Мутатора
DATASET_FILE = "data/clean/v0.1_enriched.jsonl" # Ваш чистый датасет (для поиска original)
OUTPUT_FILE = "data/calibration/curator_verdicts.jsonl"  # Куда сохраним вердикты

def main():
    # 1. Загружаем чистый датасет в память для быстрого поиска
    if not os.path.exists(DATASET_FILE):
        print(f"Ошибка: Файл {DATASET_FILE} не найден.")
        return
        
    print("Загружаю чистый датасет для поиска оригиналов...")
    clean_tasks = {}
    with open(DATASET_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                task = json.loads(line)
                # Предполагаем, что в датасете поле с текстом называется "input"
                clean_tasks[task["task_id"]] = task["input"]

    if not os.path.exists(INPUT_FILE):
        print(f"Ошибка: Файл {INPUT_FILE} не найден. Убедитесь, что Мутатор запушил его в Git.")
        return

    results = []
    
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        lines = f.readlines()

    print(f"Найдено {len(lines)} мутаций. Начинаю проверку...")

    for i, line in enumerate(lines):
        if not line.strip():
            continue
            
        m = json.loads(line)
        
        # 2. Извлекаем данные из формата Мутатора
        mutation_id = m.get("mutation_id", f"unknown_{i}")
        task_id = m.get("task_id", f"unknown_{i}")
        mutated = m.get("mutated_input", "") # ТУТ БЫЛО "mutated"
        mutation_type = m.get("mutation_type", "unknown")
        
        # 3. Ищем оригинальный текст по task_id
        original = clean_tasks.get(task_id, "")
        
        if not original or not mutated:
            print(f"[{mutation_id}] ПРОПУСК: пустой original или mutated (task_id={task_id}).")
            continue

        print(f"[{i+1}/{len(lines)}] Проверяю {mutation_id} ({mutation_type})...")
        
        # Вызываем ваш пайплайн (NLI + GigaChat)
        verdict = check_equivalence_llm(original, mutated)
        
        results.append({
            "mutation_id": mutation_id,
            "task_id": task_id,
            "mutation_type": mutation_type,
            "verdict": verdict["verdict"],
            "reason": verdict.get("reason", ""),
            "method": verdict.get("method", "unknown")
        })

    # Сохраняем результаты
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Считаем статистику
    total = len(results)
    accepted = sum(1 for r in results if r["verdict"] == "equivalent")
    rejected = sum(1 for r in results if r["verdict"] == "rejected")
    
    print("\n--- ГОТОВО ---")
    print(f"Всего проверено: {total}")
    print(f"Принято (equivalent): {accepted}")
    print(f"Отклонено (rejected): {rejected}")
    print(f"Результаты сохранены в {OUTPUT_FILE}")

if __name__ == "__main__":
    main()