import os
import json
import random
import re
import argparse
from dotenv import load_dotenv

load_dotenv()

from langchain_gigachat.chat_models import GigaChat

llm = GigaChat(
    credentials=os.getenv("GIGACHAT_CREDENTIALS"),
    verify_ssl_certs=False,
    model="GigaChat-2",
    temperature=0.7,
)

CRITICAL_WORDS = {
    "same", "both", "either", "neither", "not", "no", "only", "all", "each", "every",
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
}


def cyrillic_ratio(s: str) -> float:
    if not s:
        return 0.0
    cyr = sum(1 for c in s if "\u0400" <= c <= "\u04FF")
    return cyr / len(s)


def same_language(original: str, mutated: str) -> bool:
    orig_ratio = cyrillic_ratio(original)
    mut_ratio = cyrillic_ratio(mutated)
    if orig_ratio < 0.1 and mut_ratio > 0.3:
        return False
    if orig_ratio > 0.3 and mut_ratio < 0.1:
        return False
    return True


def extract_core(word: str):
    m = re.match(r"^([a-zA-Zа-яА-ЯёЁ]+)(.*)$", word)
    if not m:
        return word, ""
    return m.group(1), m.group(2)


def strip_punct(word: str) -> str:
    return re.sub(r"^[^\w]+|[^\w]+$", "", word)


def is_protected_word(word: str, index: int) -> bool:
    clean = strip_punct(word)
    if not clean:
        return True
    if any(ch.isdigit() for ch in clean):
        return True
    core, _ = extract_core(clean)
    if len(core) < 4:
        return True
    if core[0].isupper() and index > 0:
        return True
    if core.isupper() and len(core) > 1:
        return True
    if word.startswith(("http", "@", "#", "$")):
        return True
    return False


def mutate_word(word: str) -> str:
    core, punctuation = extract_core(word)
    if len(core) < 3:
        return word

    typo_types = ["swap", "delete", "duplicate", "case"]
    random.shuffle(typo_types)

    for typo_type in typo_types:
        if typo_type == "swap" and len(core) > 3:
            idx = random.randint(1, len(core) - 2)
            mutated = core[:idx] + core[idx + 1] + core[idx] + core[idx + 2:]
        elif typo_type == "delete" and len(core) > 3:
            idx = random.randint(1, len(core) - 1)
            mutated = core[:idx] + core[idx + 1:]
        elif typo_type == "duplicate":
            idx = random.randint(0, len(core) - 1)
            mutated = core[:idx] + core[idx] + core[idx] + core[idx + 1:]
        elif typo_type == "case" and len(core) > 2:
            idx = random.randint(1, len(core) - 1)
            mutated = core[:idx] + core[idx].swapcase() + core[idx + 1:]
        else:
            continue

        if mutated != core and mutated:
            return mutated + punctuation

    return word


def apply_typo(text: str, intensity: str = "medium") -> str:
    words = text.split()
    if not words:
        return text

    quoted_spans = []
    for m in re.finditer(r'["“«][^"”»]+["”»]', text):
        quoted_spans.append((m.start(), m.end()))

    positions = []
    pos = 0
    for w in words:
        idx = text.find(w, pos)
        if idx == -1:
            idx = pos
        positions.append(idx)
        pos = idx + len(w)

    valid_indices = []
    for i, w in enumerate(words):
        if is_protected_word(w, i):
            continue
        w_start = positions[i]
        w_end = w_start + len(w)
        if any(s <= w_start and w_end <= e for s, e in quoted_spans):
            continue
        valid_indices.append(i)

    if not valid_indices:
        return text

    if intensity == "easy":
        k = 1
    elif intensity == "medium":
        k = min(2, max(1, round(len(valid_indices) * 0.1)))
    elif intensity == "hard":
        k = max(1, round(len(valid_indices) * 0.25))
    else:
        k = 1

    k = min(k, len(valid_indices))
    chosen = random.sample(valid_indices, k)

    for i in chosen:
        words[i] = mutate_word(words[i])

    return " ".join(words)


def get_protected_tokens(text: str):
    words = text.split()
    protected = []
    for i, w in enumerate(words):
        clean = strip_punct(w)
        if not clean:
            continue
        if any(ch.isdigit() for ch in clean):
            protected.append(clean)
        elif clean[0].isupper() and i > 0:
            protected.append(clean)
    return protected


def keep_protected_entities(original: str, mutated: str) -> bool:
    if original.strip() == mutated.strip():
        return False
    lowered = mutated.lower()
    for token in get_protected_tokens(original):
        if token.lower() not in lowered:
            return False
    return True


def strip_llm_quotes(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] in "\"'«" and s[-1] in "\"'»":
        return s[1:-1].strip()
    return s


def clean_tokens(s: str):
    out = []
    for w in s.split():
        t = strip_punct(w).lower()
        if t:
            out.append(t)
    return out


def apply_paraphrase(text: str, intensity: str = "medium"):
    is_english = cyrillic_ratio(text) < 0.1

    if is_english:
        hint = {
            "easy": "Make a light paraphrase: replace a few words with synonyms, keep structure almost the same.",
            "medium": "Paraphrase the question, changing sentence structure but preserving all meaning.",
            "hard": "Strongly paraphrase the question with different words and constructions, but do not lose any fact.",
        }[intensity]
        prompt = f"""Paraphrase the following question.
{hint}
CRITICAL RULE 1: DO NOT TRANSLATE. Output language must match the input language (English).
CRITICAL RULE 2: Do NOT change names, titles, dates, or numbers.
CRITICAL RULE 3: Return ONLY the paraphrased text, no quotes or comments.

Question: {text}"""
    else:
        hint = {
            "easy": "Сделай лёгкий перефраз: замени несколько слов синонимами, структуру почти не меняй.",
            "medium": "Перефразируй вопрос, изменив структуру предложения, но сохранив весь смысл.",
            "hard": "Сильно перефразируй вопрос другими словами и конструкциями, но не теряй ни одного факта.",
        }[intensity]
        prompt = f"""Перефразируй следующий вопрос.
{hint}
КРИТИЧЕСКОЕ ПРАВИЛО 1: НЕ ПЕРЕВОДИ ТЕКСТ. Язык ответа = язык исходного текста.
КРИТИЧЕСКОЕ ПРАВИЛО 2: НЕ меняй имена, названия, даты и числа.
КРИТИЧЕСКОЕ ПРАВИЛО 3: Верни ТОЛЬКО перефразированный текст, без кавычек и комментариев.

Вопрос: {text}"""

    try:
        response = llm.invoke(prompt)
        result = strip_llm_quotes(response.content)
        if not result:
            return None
        if not same_language(text, result):
            print("⚠️ paraphrase: язык изменён — отклоняю")
            return None
        if not keep_protected_entities(text, result):
            print("⚠️ paraphrase: потеряна защищённая сущность — отклоняю")
            return None
        return result
    except Exception as e:
        print(f"Ошибка GigaChat (paraphrase): {e}")
        return None


def apply_missing_condition(text: str, intensity: str = "medium"):
    num_to_remove = 2 if intensity == "hard" else 1
    is_english = cyrillic_ratio(text) < 0.1

    if is_english:
        prompt = f"""Identify {num_to_remove} optional detail(s) in the following question that can be removed while keeping it meaningful.

Question: {text}

Return ONLY valid JSON like:
{{"remove": ["exact substring to remove"]}}

Rules:
- Each item in "remove" MUST be an EXACT substring of the question (character-for-character match)
- Do NOT remove proper nouns (names, titles, cities)
- Do NOT remove numbers
- Do NOT remove interrogative words (what/which/who/where/when/why/how)
- Do NOT remove critical words (same, both, either, neither)
- Do NOT change language
- Return ONLY the JSON, nothing else"""
    else:
        prompt = f"""Определи {num_to_remove} необязательных уточнения в следующем вопросе, которые можно удалить, сохранив осмысленность.

Вопрос: {text}

Верни ТОЛЬКО валидный JSON вида:
{{"remove": ["точная подстрока для удаления"]}}

Правила:
- Каждый элемент "remove" ДОЛЖЕН быть точной подстрокой вопроса (посимвольно)
- НЕ удаляй имена собственные (имена, названия, города)
- НЕ удаляй числа
- НЕ удаляй вопросительные слова (что/какой/кто/где/когда/почему/как)
- НЕ удаляй критичные слова (same, both, either, neither)
- НЕ меняй язык
- Верни ТОЛЬКО JSON, ничего больше"""

    try:
        response = llm.invoke(prompt)
        raw = response.content.strip()
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            print("⚠️ missing_condition: LLM не вернул JSON")
            return None

        data = json.loads(m.group(0))
        to_remove = data.get("remove", [])
        if isinstance(to_remove, str):
            to_remove = [to_remove]
        to_remove = [s.strip() for s in to_remove if isinstance(s, str) and s.strip()]

        if not to_remove:
            print("⚠️ missing_condition: пустой список remove")
            return None

        result = text
        removed_count = 0
        for sub in to_remove:
            if sub in result:
                result = result.replace(sub, "", 1)
                removed_count += 1

        if removed_count == 0:
            print(f"⚠️ missing_condition: подстрока не найдена: {to_remove}")
            return None

        result = re.sub(r"\s+", " ", result).strip()
        result = re.sub(r"\s+([?.!,;:])", r"\1", result)

        if result == text.strip():
            return None
        if not same_language(text, result):
            print("⚠️ missing_condition: язык изменён")
            return None
        if not keep_protected_entities(text, result):
            print("⚠️ missing_condition: удалена защищённая сущность")
            return None

        orig_tokens = set(clean_tokens(text))
        result_tokens = set(clean_tokens(result))
        removed_tokens = orig_tokens - result_tokens
        if any(t in CRITICAL_WORDS for t in removed_tokens):
            print(f"⚠️ missing_condition: удалено критическое слово: {removed_tokens & CRITICAL_WORDS}")
            return None

        if len(clean_tokens(result)) < 3:
            print("⚠️ missing_condition: результат слишком короткий")
            return None
        if len(result) < len(text) * 0.5:
            return None
        if len(result) >= len(text):
            return None

        return result
    except Exception as e:
        print(f"Ошибка GigaChat (missing_condition): {e}")
        return None


def generate_with_retry(fn, text: str, intensity: str, max_retries: int = 2):
    for attempt in range(1, max_retries + 1):
        result = fn(text, intensity)
        if result:
            return result, attempt
        print(f"  retry {attempt}/{max_retries} для {fn.__name__}...")
    return None, max_retries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/clean/v0.1_enriched.jsonl")
    parser.add_argument("--output", default="data/mutated/mutations_kp2.jsonl")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--types", nargs="+", default=["typo", "paraphrase", "missing_condition"])
    parser.add_argument("--intensities", nargs="+", default=["easy", "medium", "hard"])
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    with open(args.input, "r", encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]

    tasks = tasks[: args.limit]
    print(f"Задач: {len(tasks)}. Типы: {args.types}. Интенсивности: {args.intensities}")

    mutations = []
    skipped = 0

    for task in tasks:
        task_id = task["task_id"]
        original = task["input"]

        for mtype in args.types:
            for intensity in args.intensities:
                mutated = None
                attempts = 0

                if mtype == "typo":
                    mutated = apply_typo(original, intensity)
                    attempts = 1
                    if mutated == original:
                        mutated = None
                elif mtype == "paraphrase":
                    mutated, attempts = generate_with_retry(apply_paraphrase, original, intensity)
                elif mtype == "missing_condition":
                    mutated, attempts = generate_with_retry(apply_missing_condition, original, intensity)

                if not mutated:
                    skipped += 1
                    print(f"SKIP: {task_id} / {mtype} / {intensity}")
                    continue

                mutations.append({
                    "mutation_id": f"m_{task_id}_{mtype}_{intensity}_01",
                    "task_id": task_id,
                    "mutation_type": mtype,
                    "intensity": intensity,
                    "original_input": original,
                    "mutated_input": mutated,
                    "attempts": attempts,
                    "mutator_version": "v0.2-kp2",
                })

    with open(args.output, "w", encoding="utf-8") as f:
        for m in mutations:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    print(f"Готово. Мутаций: {len(mutations)}, пропущено: {skipped}")
    print(f"Файл: {args.output}")


if __name__ == "__main__":
    main()