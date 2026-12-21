import json
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from llm_judge import check_equivalence_llm

INPUT_FILE = "data/mutated/mutations_kp3_full.jsonl"  # новый файл от Мутатора
OUTPUT_FILE = "data/calibration/curator_verdicts_kp3.jsonl"  # новый выход

def main():
    if not os.path.exists(INPUT_FILE):
        print(f"Ошибка: файл {INPUT_FILE} не найден.")
        return

    results = []
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]

    print(f"Найдено {len(lines)} мутаций. Начинаю проверку...")

    for i, line in enumerate(lines):
        m = json.loads(line)
        mutation_id = m.get("mutation_id", f"unknown_{i}")
        task_id = m.get("task_id", f"unknown_{i}")
        mutation_type = m.get("mutation_type", "unknown")
        expected_equiv = m.get("expected_equivalence", True)  # по умолчанию True

        # Берём original_input напрямую из файла (новый формат)
        original = m.get("original_input", "")
        mutated = m.get("mutated_input", "")

        if not original or not mutated:
            print(f"[{mutation_id}] ПРОПУСК: пустой original_input или mutated_input.")
            continue

        print(f"[{i+1}/{len(lines)}] Проверяю {mutation_id} ({mutation_type})...")

        try:
            verdict = check_equivalence_llm(original, mutated)
        except Exception as e:
            print(f"[{mutation_id}] ОШИБКА судьи: {e}")
            continue

        auto_verdict = verdict["verdict"]

        # Логика: если expected_equivalence == false (contradiction),
        # то rejected от судьи — это ОЖИДАЕМО (match), а equivalent — подозрительно
        if expected_equiv is False:
            match = (auto_verdict == "rejected")
        else:
            match = (auto_verdict == "equivalent")

        results.append({
            "mutation_id": mutation_id,
            "task_id": task_id,
            "mutation_type": mutation_type,
            "expected_equivalence": expected_equiv,
            "auto_verdict": auto_verdict,
            "reason": verdict.get("reason", ""),
            "method": verdict.get("method", "unknown"),
            "match": match,
        })

    # Сохраняем
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Статистика
    total = len(results)
    equiv_expected = [r for r in results if r["expected_equivalence"] is True]
    contra = [r for r in results if r["expected_equivalence"] is False]

    accepted = sum(1 for r in equiv_expected if r["auto_verdict"] == "equivalent")
    rejected_equiv = sum(1 for r in equiv_expected if r["auto_verdict"] == "rejected")
    contra_rejected = sum(1 for r in contra if r["auto_verdict"] == "rejected")
    contra_equiv = sum(1 for r in contra if r["auto_verdict"] == "equivalent")

    print("\n--- ГОТОВО ---")
    print(f"Всего проверено: {total}")
    print(f"Типов с expected_equivalence=true: {len(equiv_expected)}")
    print(f"  - equivalent: {accepted} ({accepted/len(equiv_expected)*100:.1f}%)")
    print(f"  - rejected:   {rejected_equiv}")
    print(f"Contradiction (expected_equivalence=false): {len(contra)}")
    print(f"  - rejected (ожидаемо): {contra_rejected}")
    print(f"  - equivalent (подозрительно): {contra_equiv}")
    print(f"Результаты: {OUTPUT_FILE}")

    # Расхождения
    mismatches = [r for r in results if not r["match"]]
    if mismatches:
        print(f"\nРАСХОЖДЕНИЯ ({len(mismatches)}):")
        for r in mismatches:
            print(f"  {r['mutation_id']}: type={r['mutation_type']}, "
                  f"expected={r['expected_equivalence']}, auto={r['auto_verdict']}")

if __name__ == "__main__":
    main()