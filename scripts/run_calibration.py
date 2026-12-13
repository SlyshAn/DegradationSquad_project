import json
from llm_judge import check_equivalence_llm
from sklearn.metrics import cohen_kappa_score

# Загружаем ручные мутации
with open("data/calibration/combined_manual.jsonl") as f:
    mutations = [json.loads(line) for line in f]

results = []
for m in mutations:
    auto = check_equivalence_llm(m["original"], m["mutated"])
    results.append({
        "mutation_id": m.get("mutation_id", f"unknown_{m['task_id']}"),
        "task_id": m["task_id"],
        "manual_verdict": m["manual_verdict"],
        "auto_verdict": auto["verdict"],
        "method": auto.get("method"),
        "match": m["manual_verdict"] == auto["verdict"],
    })

# Фильтруем только однозначные вердикты
valid = [r for r in results if r["manual_verdict"] in ("equivalent", "rejected")]
manual = [r["manual_verdict"] for r in valid]
auto = [r["auto_verdict"] for r in valid]
kappa = cohen_kappa_score(manual, auto)
print(f"Cohen's kappa (без borderline): {kappa:.3f} на {len(valid)} мутациях")

# Отдельно выводим borderline для анализа
borderline = [r for r in results if r["manual_verdict"] == "borderline"]
print(f"Borderline-случаев: {len(borderline)} (исключены из κ)")
for r in borderline:
    print(f"  {r['mutation_id']}: auto={r['auto_verdict']}")

# Выводим расхождения
for r in results:
    if not r["match"]:
        print(f"РАСХОЖДЕНИЕ: {r['mutation_id']} manual={r['manual_verdict']} auto={r['auto_verdict']} method={r['method']}")