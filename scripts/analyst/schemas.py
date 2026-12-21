#Схемы логов и мутаций
from __future__ import annotations

from typing import Any
from pydantic import BaseModel, ConfigDict, Field

class MutationRecord(BaseModel):
    """Одна запись мутации."""

    model_config = ConfigDict(extra="allow")

    mutation_id: str = Field(..., description="Уникальный ID мутации")
    task_id: str = Field(..., description="ID исходной задачи")
    mutation_type: str = Field(
        ...,
        description="Тип мутации: paraphrase, typo, mixed_languege, redundancy, "
                    "missing_condition, contradiction, order_change",
    )
    intensity: str = Field(
        ...,
        description="Интенсивность шума: easy, medium, hard",
    )
    mutated_input: str = Field("", description="Текст мутированного запроса")


class RunLog(BaseModel):
    """Одна запись лога одного прогона агента."""

    model_config = ConfigDict(extra="allow")

    run_id: str = Field(..., description="Уникальный ID прогона")
    mutation_id: str = Field("", description="ID мутации (пусто для clean)")
    task_id: str = Field("", description="ID задачи")
    agent: str = Field(..., description="Имя целевого агента")

    mutation_type: str = Field(
        "clean",
        description="Тип мутации: clean или один из 7 типов шума",
    )
    intensity: str = Field(
        "none",
        description="Интенсивность: none, easy, medium, hard",
    )

    input: str = Field("", description="Входной текст, поданный агенту")
    output: str = Field("", description="Ответ агента")
    expected_output: str = Field("", description="Эталонный ответ")

    correct: bool = Field(..., description="Вердикт судьи: ответ правильный?")
    steps: int = Field(0, description="Количество шагов агента")
    trajectory: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Траектория рассуждений агента",
    )

    tokens_in: int = Field(0, description="Входные токены")
    tokens_out: int = Field(0, description="Выходные токены")
    cost: float = Field(0.0, description="Стоимость прогона")
    latency_ms: int = Field(0, description="Задержка, мс")

    model_version: str = Field("", description="Версия модели")
    temperature: float = Field(0.0, description="Температура генерации")
    seed: int = Field(0, description="Seed")
    timestamp: str = Field("", description="Время прогона")
    expected_equivalence: bool = Field(True, description="Ожидается ли, что ответ на мутацию совпадает с эталоном. False — намеренный смыслоискажающий стресс (contradiction).",)

