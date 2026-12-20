"""
Адаптивный поиск уязвимостей.

Читает фидбек Аналитика (D) в формате JSONL:
    {"mutation_id": "...", "task_id": "...", "mutation_type": "...", "intensity": "...", "degradation": 0.0..1.0}
(если поле называется "score" или "drop" — тоже понимает).

Считает среднюю деградацию по комбинациям (тип × интенсивность),
выбирает следующие комбинации для тестирования (exploit + explore),
сохраняет план в JSON для запуска:
    python scripts/mutator.py --plan data/mutated/adaptive_plan.json --output ...
"""

import json
import random
import argparse
from collections import defaultdict

ALL_TYPES = [
    "typo",
    "paraphrase",
    "mixed_language",
    "redundancy",
    "missing_condition",
    "contradiction",
    "order_change",
]

INTENSITIES = ["easy", "medium", "hard"]


def load_feedback(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_degradation(row: dict) -> float:
    for key in ("degradation", "score", "drop", "degradation_score"):
        if key in row:
            try:
                return float(row[key])
            except (TypeError, ValueError):
                pass
    return 0.0


def score_combos(feedback):
    stats = defaultdict(lambda: {"sum": 0.0, "n": 0})
    for row in feedback:
        mtype = row.get("mutation_type")
        intensity = row.get("intensity")
        if not mtype or not intensity:
            continue
        key = (mtype, intensity)
        stats[key]["sum"] += get_degradation(row)
        stats[key]["n"] += 1
    return {k: v["sum"] / v["n"] for k, v in stats.items() if v["n"] > 0}


def sample_combos(stats, n: int, epsilon: float = 0.25):
    all_combos = [(t, i) for t in ALL_TYPES for i in INTENSITIES]
    chosen = []
    for _ in range(n):
        if random.random() < epsilon:
            chosen.append(random.choice(all_combos))
        else:
            # exploit: максимум средней деградации; при равенстве — случайный выбор
            chosen.append(max(all_combos, key=lambda c: (stats.get(c, 0.0), random.random())))
    return chosen


def build_plan(combos, task_ids, max_per_combo: int = 2):
    """Сопоставляет комбинации с задачами датасета."""
    plan = []
    task_queue = list(task_ids)
    per_combo = defaultdict(int)
    for mtype, intensity in combos:
        used = 0
        for tid in task_queue:
            if used >= max_per_combo:
                break
            plan.append({
                "task_id": tid,
                "mutation_type": mtype,
                "intensity": intensity,
            })
            used += 1
    return plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feedback", required=True, help="JSONL с фидбеком Аналитика")
    parser.add_argument("--input", default="data/clean/v0.1_enriched.jsonl",
                        help="Чистый датасет, чтобы взять task_id")
    parser.add_argument("--n", type=int, default=15, help="Сколько комбинаций выбрать")
    parser.add_argument("--epsilon", type=float, default=0.25, help="Доля exploration")
    parser.add_argument("--max-per-combo", type=int, default=2)
    parser.add_argument("--out", default="data/mutated/adaptive_plan.json")
    args = parser.parse_args()

    feedback = load_feedback(args.feedback)
    stats = score_combos(feedback)

    print("Средняя деградация по комбинациям (тип × интенсивность):")
    if not stats:
        print("  (пусто — фидбек ещё не собран, план будет случайным)")
    for (mtype, intensity), val in sorted(stats.items(), key=lambda x: -x[1]):
        print(f"  {mtype:20s} {intensity:7s}  {val:.3f}")

    combos = sample_combos(stats, args.n, args.epsilon)

    with open(args.input, "r", encoding="utf-8") as f:
        task_ids = [json.loads(line)["task_id"] for line in f if line.strip()]

    plan = build_plan(combos, task_ids, args.max_per_combo)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)

    print(f"\nПлан следующей партии ({len(plan)} записей) сохранён в {args.out}:")
    for item in plan[:20]:
        print(f"  {item['task_id']} | {item['mutation_type']} | {item['intensity']}")
    if len(plan) > 20:
        print(f"  ... и ещё {len(plan) - 20}")


if __name__ == "__main__":
    main()