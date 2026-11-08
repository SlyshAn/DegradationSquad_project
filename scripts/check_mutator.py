import json
import os
import sys

# Добавляем папку scripts в пути, чтобы импорт работал корректно
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from llm_judge import check_equivalence_llm

# Пути к файлам (замените, если Мутатор назвал файл иначе)
INPUT_FILE = "data/calibration/manual_mutations.jsonl"  # Файл от Мутатора
OUTPUT_FILE = "data/calibration/curator_verdicts.jsonl"  # Куда сохраним вердикты

def main():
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
        
        # Извлекаем данные из формата Мутатора
        task_id = m.get("task_id", f"unknown_{i}")
        original = m.get("original", "")
        mutated = m.get("mutated", "")
        mutation_type = m.get("mutation_type", "unknown")
        
        # Генерируем mutation_id, так как Мутатор его не прислал
        mutation_id = f"{task_id}_m{i:03d}"
        
        if not original or not mutated:
            print(f"[{mutation_id}] ПРОПУСК: пустой original или mutated.")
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