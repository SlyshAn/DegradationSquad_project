import os
import json
from langchain_gigachat.chat_models import GigaChat
from dotenv import load_dotenv
load_dotenv()

# Клиент создаётся один раз при импорте модуля
client = GigaChat(
    credentials=os.getenv("GIGACHAT_CREDENTIALS"),  # ключ из переменной окружения
    verify_ssl_certs=False,
    model="GigaChat-2-Pro",
)

PROMPT_TEMPLATE = """Ты — эксперт по проверке эквивалентности задач.
Оригинал: {original}
Мутация: {mutated}

Вопрос: Отвечает ли мутация на тот же вопрос, что и оригинал?
Если да, то правильный ответ на мутацию должен совпадать с правильным ответом на оригинал.
Если мутация меняет смысл (убрано условие, изменено число, дата, сущность, отрицание) — она НЕ эквивалентна.

Обрати внимание: если мутация меняет направление сравнения (старше/младше, больше/меньше) или отрицание (да/нет), правильный ответ меняется, поэтому это НЕ эквивалентная мутация.

Также: Если из вопроса удалена ключевая сущность (название, город, имя, число), без которой ответ становится неоднозначным или невозможным — это rejected. Не считай мутацию эквивалентной только потому, что вопрос грамматически корректен.
НО: если удалено НЕОБЯЗАТЕЛЬНОЕ уточнение (прилагательное, год, город, не влияющий на ответ), и вопрос остаётся решаемым с тем же ответом — это equivalent.

Также: Если мутированный текст на другом языке, чем оригинал (например, оригинал на английском, а мутация на русском) — это rejected, даже если перевод точный. Важно: смешанный язык (вставки английского в русский или наоборот) — это шум, а не смена языка задачи. Если смысл сохранён — equivalent.

Также: Опечатки (1–2 символа: пропуск, замена, перестановка букв), не меняющие узнаваемость слова, считаются эквивалентными. Например, heeld → held, estatte → estate. Не отклоняй мутацию только из-за опечатки, если слово легко восстановить.

Также: Перестановка частей вопроса (order_change) — это шум. Если после перестановки вопрос задаёт тот же смысл (те же сущности, те же условия, тот же ответ) — это equivalent. Не отклоняй только из-за того, что порядок слов изменился.

Также: Противоречие (contradiction) — это когда добавлено условие или утверждение, 
КОНФЛИКТУЮЩЕЕ с исходным вопросом, или когда два условия взаимоисключающие 
(например, «оба родились в один день» при вопросе «кто старше», или «фильм 2015 года, 
но вышел в 2010»). Это rejected.
Если добавлено сомнение/риторика, но оно НЕ создаёт конфликта с условиями вопроса — 
это НЕ contradiction, оценивай по смыслу (обычно equivalent).

Ответь строго в формате JSON:
{{"verdict": "equivalent" | "rejected", "reason": "одно предложение"}}"""


def check_equivalence_llm(original: str, mutated: str) -> dict:
    prompt = PROMPT_TEMPLATE.format(original=original, mutated=mutated)

    try:
        response = client.invoke(prompt)
        content = response.content.strip()

        # Очистка markdown-обёртки, если модель её добавила
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:].strip()

        result = json.loads(content)

        if result.get("verdict") not in ("equivalent", "rejected"):
            raise ValueError(f"Некорректный verdict: {result.get('verdict')}")

        result["method"] = "llm_gigachat"
        return result

    except json.JSONDecodeError as e:
        return {
            "verdict": "rejected",
            "reason": f"JSON parse error: {str(e)}; raw: {content[:100]}",
            "method": "llm_gigachat_error",
        }
    except Exception as e:
        return {
            "verdict": "rejected",
            "reason": f"LLM call error: {str(e)}",
            "method": "llm_gigachat_error",
        }