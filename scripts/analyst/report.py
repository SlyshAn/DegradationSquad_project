#Генерация отчёта
from __future__ import annotations

from typing import Any


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def render_markdown(result: dict[str, Any]) -> str:
    agent_name = result["target_agent"]
    agent = result["agents"][agent_name]
    worst = agent["worst_case"]

    lines = [
        "# Профиль устойчивости (Robustness Profile)",
        "",
        f"- **Целевой агент:** `{agent_name}`",
        f"- **Базовая точность (Baseline Accuracy):** {_fmt(agent['baseline_accuracy'])}",
        "  *(Доля правильных ответов на чистых логах).*",
        f"- **Оценка устойчивости (Robustness Score):** {_fmt(agent['robustness_score'])}",
        "  *(Показывает, какую долю качества агент сохраняет под шумом. 1.0 = всё хорошо, 0.0 = полностью ломается).*",
        f"- **Покрытие (Coverage):** {agent['coverage']:.1%}",
        "  *(Доля проверенных комбинаций из 21 возможной: 7 типов шума × 3 уровня интенсивности).*",
        "",
        "## 🚨 Худший случай (Worst-case)",
        "",
        "Самый плохой тип шума. На ней агент показывает наибольшее падение качества.",
        "",
        f"- **Тип мутации:** `{worst['mutation_type']}`",
        f"- **Интенсивность:** `{worst['intensity']}`",
        f"- **Точность на этой мутации:** {_fmt(worst['accuracy'])}",
        f"- **Падение относительно baseline (Delta):** {_fmt(worst['delta'])}",
        f"- **95% Доверительный интервал:** [{_fmt(worst['ci_low'])}, {_fmt(worst['ci_high'])}]",
        "",
        "## 📋 Все проверенные комбинации",
        "",
        "|Тип мутации|Интенсивность|Кол-во тестов|Точность|Падение|Довер. интервал|Среднее шагов|Ср. стоимость|",
        "|---|---|---:|---:|---:|---|---:|---:|",
    ]

    for combo in agent["combos"]:
        ci = f"{_fmt(combo['ci_low'])}, {_fmt(combo['ci_high'])}"
        lines.append(
            "| {mutation_type} | {intensity} | {n} | {accuracy} | {delta} | {ci} | {steps} | {cost} |".format(
                mutation_type=combo["mutation_type"],
                intensity=combo["intensity"],
                n=combo["n"],
                accuracy=_fmt(combo["accuracy"]),
                delta=_fmt(combo["delta"]),
                ci=ci,
                steps=_fmt(combo["avg_steps"], 2),
                cost=_fmt(combo["avg_cost_usd"], 4),
            )
        )
        

    lines += [
        "",
        "1. **Падение (Delta):** Разница между точностью на вводе и на мутации. Если Delta = 0.4, это значит, что агент потерял 40% правильных ответов по сравнению с начальным предложение.",
        "2. **Количество тестов (n):** Если n маленькое (например, 1–2), метрики нестабильны. Чем больше `n`, тем выше точность.",
        "3. **95% ДИ (Доверительный интервал):** Показывает разброс. Широкий интервал означает, что данных мало. Узкий — что оценка надежная.",
        "4. **Средняя стоимость и шаги:** Показывают, насколько дороже и дольше агент работает под шумом.", ""
    ]
    return "\n".join(lines)
