#Расчёт метрик. accuracy, Δ, robustness score, worst-case, coverage, стоимость, latency, bootstrap-CI.
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .schemas import RunLog

MUTATION_TYPE_LABELS: dict[str, str] = {
    "paraphrase": "перефраз",
    "typo": "опечатки",
    "mixed_lang": "смешанный язык",
    "redundancy": "избыточность",
    "missing_condition": "пропуск условия",
    "contradiction": "противоречие",
    "reorder": "перестановка",
    "clean": "чистый ввод",
    "unknown": "неизвестно",
}

INTENSITY_LABELS: dict[str, str] = {
    "none": "нет",
    "easy": "низкая",
    "medium": "средняя",
    "hard": "высокая",
    "unknown": "неизвестно",
}


def label_mutation_type(value: str) -> str:
    return MUTATION_TYPE_LABELS.get(value, value)


def label_intensity(value: str) -> str:
    return INTENSITY_LABELS.get(value, value)
    
DEFAULT_TYPES = [
    "paraphrase",
    "typo",
    "mixed_lang",
    "redundancy",
    "missing_condition",
    "contradiction",
    "reorder",
]
INTENSITIES = ["easy", "medium", "hard"]


def read_jsonl(path: str | Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_logs(path: str | Path) -> list[RunLog]:
    return [RunLog.model_validate(row) for row in read_jsonl(path)]


def logs_to_df(logs: list[RunLog]) -> pd.DataFrame:
    return pd.DataFrame([log.model_dump() for log in logs])


def bootstrap_ci(values, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42):
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return None, None
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(n_boot):
        means[i] = rng.choice(arr, size=arr.size, replace=True).mean()
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def analyze_frames(
    baseline_df: pd.DataFrame,
    mutated_df: pd.DataFrame,
    target_agent: str = "langgraph",
    type_weights: dict[str, float] | None = None,
    expert_worst_case: dict[str, Any] | None = None,
    exclude_stress: bool = True,
    solvable_only: bool = True,) -> dict[str, Any]:
    if baseline_df.empty:
        raise ValueError("baseline_df пуст")
    if mutated_df.empty:
        raise ValueError("mutated_df пуст")

    # Совместимость со старыми логами и тестами без этих колонок
    if "expected_equivalence" not in mutated_df.columns:
        mutated_df = mutated_df.copy()
        mutated_df["expected_equivalence"] = True

    baseline_acc = baseline_df.groupby("agent")["correct"].mean().to_dict()

    # Решаемые задачи: task_id, где baseline correct=True (отдельно по агенту)
    solvable_by_agent: dict[str, set[str]] = {}
    if "task_id" in baseline_df.columns:
        ok = baseline_df[baseline_df["correct"].astype(bool)]
        solvable_by_agent = ok.groupby("agent")["task_id"].apply(set).to_dict()

    agents = sorted(mutated_df["agent"].dropna().unique().tolist())

    result: dict[str, Any] = {
        "target_agent": target_agent,
        "baseline_accuracy": {k: float(v) for k, v in baseline_acc.items()},
        "agents": {},
        "expert_worst_case": expert_worst_case,
        "filters": {
            "exclude_stress": exclude_stress,
            "solvable_only": solvable_only,
        },
    }

    for agent in agents:
        base_overall = baseline_acc.get(agent)
        if base_overall is None:
            continue

        adf_all = mutated_df[mutated_df["agent"] == agent]

        # 1) Исключаем стресс expected_equivalence=False
        if exclude_stress:
            stress_mask = ~adf_all["expected_equivalence"].astype(bool)
            stress_rows = adf_all[stress_mask]
            adf = adf_all[~stress_mask]
        else:
            stress_rows = adf_all.iloc[0:0]
            adf = adf_all

        # 2) Оставляем только решаемые задачи
        solvable = solvable_by_agent.get(agent, set())
        if solvable_only and solvable and "task_id" in adf.columns:
            unsolvable_rows = adf[~adf["task_id"].isin(solvable)]
            adf = adf[adf["task_id"].isin(solvable)]
            # на решаемых задачах baseline = 1.0 по определению
            base = 1.0
        else:
            unsolvable_rows = adf.iloc[0:0]
            base = float(base_overall)

        combos: list[dict[str, Any]] = []
        if not adf.empty:
            for (mutation_type, intensity), group in adf.groupby(
                ["mutation_type", "intensity"], dropna=False
            ):
                vals = group["correct"].astype(bool).tolist()
                acc = float(np.mean(vals)) if vals else 0.0
                ci_low, ci_high = bootstrap_ci([1.0 if v else 0.0 for v in vals])
                combos.append({
                    "mutation_type": str(mutation_type),
                    "intensity": str(intensity),
                    "n": int(len(vals)),
                    "accuracy": acc,
                    "delta": float(base - acc),
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "avg_steps": float(group["steps"].mean()),
                    "avg_cost_usd": float(group["cost_usd"].mean()),
                    "avg_latency_ms": float(group["latency_ms"].mean()),
                })

        # Если после фильтров комбинаций нет — не падаем, сохраняем пустой профиль
        if not combos:
            result["agents"][agent] = {
                "baseline_accuracy": float(base),
                "baseline_accuracy_overall": float(base_overall),
                "weighted_delta": 0.0,
                "robustness_score": None,
                "worst_case": None,
                "coverage": 0.0,
                "coverage_max_possible": 18 / 21 if exclude_stress else 1.0,
                "type_summary": {},
                "combos": [],
                "excluded": {
                    "stress_expected_false": int(len(stress_rows)),
                    "stress_mutation_ids": sorted(set(stress_rows["mutation_id"].astype(str))) if "mutation_id" in stress_rows.columns else [],
                    "unsolvable": int(len(unsolvable_rows)),
                    "unsolvable_task_ids": sorted(set(unsolvable_rows["task_id"].astype(str))) if "task_id" in unsolvable_rows.columns else [],
                    "counts_by_type": stress_rows["mutation_type"].value_counts().to_dict() if len(stress_rows) else {},
                },
            }
            continue

        weights = type_weights or {}
        wsum = 0.0
        wdelta = 0.0
        for combo in combos:
            w = float(weights.get(combo["mutation_type"], 1.0))
            wsum += w
            wdelta += w * combo["delta"]

        weighted_delta = wdelta / wsum if wsum else 0.0
        robustness = 1.0 - (weighted_delta / base) if base else None
        worst = max(combos, key=lambda c: c["delta"])

        type_summary: dict[str, dict[str, float]] = {}
        for mutation_type in sorted({c["mutation_type"] for c in combos}):
            sub = [c for c in combos if c["mutation_type"] == mutation_type]
            type_summary[mutation_type] = {
                "mean_delta": float(np.mean([c["delta"] for c in sub])),
                "n_combos": int(len(sub)),
            }

        coverage = len(combos) / (len(DEFAULT_TYPES) * len(INTENSITIES))

        result["agents"][agent] = {
            "baseline_accuracy": float(base),
            "baseline_accuracy_overall": float(base_overall),
            "weighted_delta": float(weighted_delta),
            "robustness_score": robustness,
            "worst_case": worst,
            "coverage": float(coverage),
            "coverage_max_possible": 18 / 21 if exclude_stress else 1.0,
            "type_summary": type_summary,
            "combos": sorted(combos, key=lambda c: (c["mutation_type"], c["intensity"])),
            "excluded": {
                "stress_expected_false": int(len(stress_rows)),
                "stress_mutation_ids": sorted(set(stress_rows["mutation_id"].astype(str))) if "mutation_id" in stress_rows.columns else [],
                "unsolvable": int(len(unsolvable_rows)),
                "unsolvable_task_ids": sorted(set(unsolvable_rows["task_id"].astype(str))) if "task_id" in unsolvable_rows.columns else [],
                "counts_by_type": stress_rows["mutation_type"].value_counts().to_dict() if len(stress_rows) else {},
            },
        }

    if target_agent not in result["agents"]:
        if not result["agents"]:
            raise ValueError("Нет ни одного агента с baseline accuracy")
        target_agent = next(iter(result["agents"]))
        result["target_agent"] = target_agent

    return result


def analyze_files(
    baseline_path: str | Path,
    logs_path: str | Path,
    target_agent: str = "langgraph",
    weights_path: str | Path | None = None,
    expert_worst_case_path: str | Path | None = None,
) -> dict[str, Any]:
    baseline_df = logs_to_df(load_logs(baseline_path))
    mutated_df = logs_to_df(load_logs(logs_path))

    type_weights = None
    if weights_path:
        type_weights = json.loads(Path(weights_path).read_text(encoding="utf-8"))

    expert = None
    if expert_worst_case_path:
        expert = json.loads(Path(expert_worst_case_path).read_text(encoding="utf-8"))

    return analyze_frames(
        baseline_df=baseline_df,
        mutated_df=mutated_df,
        target_agent=target_agent,
        type_weights=type_weights,
        expert_worst_case=expert,
    )


def build_feedback(
    result: dict[str, Any],
    mutations_path: str | Path | None = None,
    out_path: str | Path | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    agent = result["agents"][result["target_agent"]]
    ranked = sorted(
        agent["type_summary"].items(),
        key=lambda kv: kv[1]["mean_delta"],
        reverse=True,
    )
    wc = agent["worst_case"]

    feedback: dict[str, Any] = {
        "target_agent (целевой агент)": result["target_agent"],
        "worst_case (худший случай)": None if wc is None else {
            "mutation_type (тип мутации)": wc["mutation_type"],
            "mutation_type_ru (тип по-русски)": label_mutation_type(wc["mutation_type"]),
            "intensity (интенсивность)": wc["intensity"],
            "intensity_ru (интенсивность по-русски)": label_intensity(wc["intensity"]),
            "n (количество тестов)": wc["n"],
            "accuracy (точность)": round(wc["accuracy"], 3),
            "delta (падение)": round(wc["delta"], 3),
            "ci (доверительный интервал)": [round(wc["ci_low"], 3), round(wc["ci_high"], 3)],
            "avg_steps (среднее шагов)": round(wc["avg_steps"], 2),
            "avg_cost_usd (средняя стоимость)": round(wc["avg_cost_usd"], 4),
        },
        "top_mutation_types (топ типов мутаций)": [
            {
                "mutation_type (тип мутации)": k,
                "mutation_type_ru (тип по-русски)": label_mutation_type(k),
                "mean_delta (среднее падение)": round(float(v["mean_delta"]), 3),
                "n_combos (количество комбинаций)": int(v["n_combos"]),
            }
            for k, v in ranked[:top_k]
        ],
        "excluded (исключённые)": agent.get("excluded", {}),
        "action (рекомендация)": (
            "Увеличить число мутаций этих типов и проверить интенсивности "
            "с максимальным падением. Передать результат Мутатору."
        ),
    }

    if out_path is not None:
        if mutations_path is None:
            raise ValueError("mutations_path обязателен, когда задан out_path")

        deltas: dict[tuple[str, str], float] = {}
        for c in agent["combos"]:
            d = float(c["delta"])
            deltas[(c["mutation_type"], c["intensity"])] = max(0.0, min(1.0, d))

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        seen: set[str] = set()
        n = 0
        missing_non_stress = 0
        skipped_stress = 0

        with open(out, "w", encoding="utf-8") as f:
            for i, row in enumerate(read_jsonl(mutations_path)):
                mid = row.get("mutation_id") or (
                    f"m_{row.get('task_id')}_{row.get('mutation_type')}_"
                    f"{row.get('intensity')}_{i:02d}"
                )
                if mid in seen:
                    continue
                seen.add(mid)

                mtype = row.get("mutation_type", "unknown")
                intensity = row.get("intensity", "unknown")
                is_stress = (mtype == "contradiction") or (row.get("expected_equivalence") is False)

                deg = deltas.get((mtype, intensity))
                if deg is None:
                    if is_stress:
                        # это исключённый стресс
                        deg = 0.0
                        skipped_stress += 1
                    else:
                        missing_non_stress += 1
                        deg = 0.0

                f.write(
                    json.dumps(
                        {
                            "mutation_id": mid,
                            "task_id": row.get("task_id", ""),
                            "mutation_type": mtype,
                            "intensity": intensity,
                            "degradation": round(deg, 4),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                n += 1

        if missing_non_stress:
            print(f"WARNING: {missing_non_stress} mutation_id без combo (не стресс), degradation=0.0")
        feedback["adaptive_jsonl_rows"] = n
        feedback["adaptive_skipped_stress"] = skipped_stress

    return feedback
