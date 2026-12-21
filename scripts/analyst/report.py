#Генерация отчёта
from __future__ import annotations

from typing import Any

from .metrics import label_intensity, label_mutation_type

def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def render_markdown(result: dict[str, Any]) -> str:
    agent_name = result["target_agent"]
    agent = result["agents"][agent_name]
    worst = agent["worst_case"]

    lines = [
        "# Профиль устойчивости",
        "",
        f"- **Целевой агент:** `{agent_name}`",
        f"- **Базовая точность (Baseline Accuracy):** {_fmt(agent['baseline_accuracy'])}",
        "  *(Доля правильных ответов на чистых логах).*",
        f"- **Оценка устойчивости (Robustness Score):** {_fmt(agent['robustness_score'])}",
        "  *(Показывает, какую долю качества агент сохраняет под шумом. 1.0 = всё хорошо, 0.0 = полностью ломается).*",
        f"- **Покрытие (Coverage):** {agent['coverage']:.1%}",
        "  *(Доля проверенных комбинаций из 21 возможной: 7 типов шума × 3 уровня интенсивности).*",
        "",
        "## Худший случай",
        "",
        "Самый плохой тип шума. На ней агент показывает наибольшее падение качества.",
        "",
        f"- **Тип мутации (`mutation_type`):** `{ worst["mutation_type"]}` — {label_mutation_type( worst["mutation_type"])}",
        f"- **Интенсивность (`intensity`):** `{ worst["intensity"]}` — {label_intensity( worst["intensity"])}",
        f"- **Точность на этой мутации:** {_fmt(worst['accuracy'])}",
        f"- **Падение относительно baseline (Delta):** {_fmt(worst['delta'])}",
        f"- **95% Доверительный интервал:** [{_fmt(worst['ci_low'])}, {_fmt(worst['ci_high'])}]",
        "",
        "",
        "## Все комбинации",
        "",
        "|Тип мутации|Интенсивность|Кол-во тестов|Точность|Падение|Довер. интервал|Среднее шагов|Ср. стоимость|",
        "|---|---|---:|---:|---:|---|---:|---:|",
    ]

    for combo in agent["combos"]:
        ci = f"{_fmt(combo['ci_low'])}, {_fmt(combo['ci_high'])}"
        mt = combo["mutation_type"]
        inten = combo["intensity"]
        lines.append(
            "| {mt} ({mt_ru}) | {inten} ({int_ru}) | {n} | {accuracy} | {delta} | {ci} | {steps} | {cost} |".format(
                mt=mt,
                mt_ru=label_mutation_type(mt),
                inten=inten,
                int_ru=label_intensity(inten),
                n=combo["n"],
                accuracy=_fmt(combo["accuracy"]),
                delta=_fmt(combo["delta"]),
                ci=ci,
                steps=_fmt(combo["avg_steps"], 2),
                cost=_fmt(combo["avg_cost_usd"], 6),
            )
        )

        excluded = agent.get("excluded") or {}
    lines += [
        "",
        "## Исключённые мутации",
        "",
        f"- **Стресс-мутации:** {excluded.get('stress_expected_false', 0)}",
        f"- **Нерешённые задачи:** {excluded.get('unsolvable', 0)}",
        "",
    ]
    counts = excluded.get("counts_by_type") or {}
    if counts:
        lines.append("| Тип мутации | Кол-во исключённых |")
        lines.append("|---|---:|")
        for k, v in sorted(counts.items()):
            lines.append(f"| {k} ({label_mutation_type(k)}) | {v} |")
        lines.append("")
    lines.append(
        "Мутации с намеренным смыслоискажающим стрессом исключены"
    )
    lines.append("")    

    lines += [
        "", "## Пояснения:",
        "1. **Падение (Delta):**  разница между точностью на исходном вводе и точностью после мутации. Если Delta = 0,2, значит, агент потерял 20% правильных ответов относительно исходного предложения.",
        "2. **Количество тестов (n):** Чем больше n, тем точнее оценка.",
        "3. **95% ДИ (Доверительный интервал):** Означает разброс данных, если большой, то данных мало, а если узкий, то оценка надежная.",
        "4. **Средняя стоимость и шаги:** Показывает длительность и стоимость работы агента.", ""
    ]
    return "\n".join(lines)
