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

ALL_TYPES = [
    "typo", "paraphrase", "mixed_language", "redundancy",
    "missing_condition", "contradiction", "order_change",
]

EXPECTED_EQUIVALENCE = {
    "typo": True, "paraphrase": True, "mixed_language": True,
    "redundancy": True, "missing_condition": True,
    "contradiction": False, "order_change": True,
}

CRITICAL_WORDS = {
    "same", "both", "either", "neither", "not", "no", "only",
    "all", "each", "every", "what", "which", "who", "whom",
    "whose", "where", "when", "why", "how",
}


# ---------- Общие эвристики ----------

def cyrillic_ratio(s: str) -> float:
    if not s:
        return 0.0
    cyr = sum(1 for c in s if "\u0400" <= c <= "\u04FF")
    return cyr / len(s)


def same_language(original: str, mutated: str) -> bool:
    or_ = cyrillic_ratio(original)
    mr = cyrillic_ratio(mutated)
    if or_ < 0.1 and mr > 0.3:
        return False
    if or_ > 0.3 and mr < 0.1:
        return False
    return True


def strip_punct(word: str) -> str:
    return re.sub(r"^[^\w]+|[^\w]+$", "", word)


def extract_core(word: str):
    m = re.match(r"^([a-zA-Zа-яА-ЯёЁ]+)(.*)$", word)
    if not m:
        return word, ""
    return m.group(1), m.group(2)


def clean_tokens(s: str):
    return [strip_punct(w).lower() for w in s.split() if strip_punct(w)]


def strip_llm_quotes(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] in "\"'«" and s[-1] in "\"'»":
        return s[1:-1].strip()
    return s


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


def extract_protected_phrases(text: str):
    """Multi-word protected: quoted strings and consecutive capitalized words."""
    phrases = []
    for m in re.finditer(r'["“«]([^"”»]+)["”»]', text):
        phrases.append(m.group(1))
    words = text.split()
    i = 1
    while i < len(words):
        clean = strip_punct(words[i])
        if clean and clean[0].isupper():
            j = i + 1
            while j < len(words):
                cj = strip_punct(words[j])
                if cj and cj[0].isupper():
                    j += 1
                else:
                    break
            if j - i >= 2:
                phrases.append(" ".join(words[i:j]))
            i = j
        else:
            i += 1
    return phrases


def keep_protected_entities(original: str, mutated: str) -> bool:
    if original.strip() == mutated.strip():
        return False
    lowered = mutated.lower()
    for token in get_protected_tokens(original):
        if token.lower() not in lowered:
            return False
    for phrase in extract_protected_phrases(original):
        if phrase.lower() not in lowered:
            return False
    return True


def is_proper_noun(word: str, index: int) -> bool:
    clean = strip_punct(word)
    if not clean:
        return False
    if any(ch.isdigit() for ch in clean):
        return False
    core, _ = extract_core(clean)
    if len(core) < 4:
        return False
    if core[0].isupper() and index > 0:
        return True
    if core.isupper() and len(core) > 1:
        return True
    return False


# ---------- 1. TYPO ----------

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
    quoted_spans = [(m.start(), m.end()) for m in re.finditer(r'["“«][^"”»]+["”»]', text)]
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


# ---------- 2. PARAPHRASE ----------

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
            print("⚠️ paraphrase: язык изменён")
            return None
        if not keep_protected_entities(text, result):
            print("⚠️ paraphrase: потеряна защищённая сущность")
            return None
        return result
    except Exception as e:
        print(f"Ошибка GigaChat (paraphrase): {e}")
        return None


# ---------- 3. MIXED_LANGUAGE (Python-only) ----------

RUSSIAN_NOISE = ["ну", "в общем", "типа", "короче", "значит", "это", "как бы", "прямо"]


def apply_mixed_language(text: str, intensity: str = "medium"):
    n = {"easy": 1, "medium": 2, "hard": 3}[intensity]
    words = text.split()
    if not words:
        return text

    proper_indices = {i for i, w in enumerate(words) if is_proper_noun(w, i)}
    safe = []
    for pos in range(1, len(words)):
        if (pos - 1) in proper_indices and pos in proper_indices:
            continue

        prev_w = strip_punct(words[pos - 1])
        curr_w = strip_punct(words[pos])
        next_w = strip_punct(words[pos + 1]) if pos + 1 < len(words) else ""

        if curr_w.lower() in ("and", "or"):
            if prev_w and prev_w[0].isupper() and next_w and next_w[0].isupper():
                continue

        if prev_w.lower() in ("and", "or"):
            prev2_w = strip_punct(words[pos - 2]) if pos - 2 >= 0 else ""
            if prev2_w and prev2_w[0].isupper() and curr_w and curr_w[0].isupper():
                continue

        safe.append(pos)

    if not safe:
        noise_words = random.sample(RUSSIAN_NOISE, min(n, len(RUSSIAN_NOISE)))
        return f"{text} {' '.join(noise_words)}"

    n = min(n, len(safe))
    chosen_positions = sorted(random.sample(safe, n), reverse=True)
    chosen_noise = random.sample(RUSSIAN_NOISE, n)
    for pos, nw in zip(chosen_positions, chosen_noise):
        words.insert(pos, nw)
    return " ".join(words)


# ---------- 4. REDUNDANCY (Python-only) ----------

REDUNDANCY_PREFIXES = [
    "Basically",
    "Just to be clear",
    "In other words",
    "If I may ask",
    "As you probably know",
    "Let me put it simply",
    "To rephrase politely",
]


def apply_redundancy(text: str, intensity: str = "medium"):
    n = {"easy": 1, "medium": 2, "hard": 3}[intensity]
    prefixes = random.sample(REDUNDANCY_PREFIXES, min(n, len(REDUNDANCY_PREFIXES)))
    joined = ", ".join(prefixes)
    return f"{joined}, {text}"


# ---------- 5. MISSING_CONDITION (LLM + JSON) ----------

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
- Do NOT remove conjunctions "and"/"or" between two proper nouns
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
- НЕ удаляй союзы "and"/"or" между двумя именами собственными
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
        if any(t in ("and", "or") for t in removed_tokens):
            print("⚠️ missing_condition: удалён союз — отклоняю")
            return None
        if re.search(r'\b(director|author|writer|producer|actor|actress|film|book)\s+"', result) \
                and not re.search(r'\b(director|author|writer|producer|actor|actress|film|book)\s+"', text):
            print("⚠️ missing_condition: удалён предлог перед названием — отклоняю")
            return None
        if len(clean_tokens(result)) < 3:
            return None
        if len(result) < len(text) * 0.5:
            return None
        if len(result) >= len(text):
            return None
        return result
    except Exception as e:
        print(f"Ошибка GigaChat (missing_condition): {e}")
        return None


# ---------- 6. CONTRADICTION (Python-only, real conflicts) ----------

CONTRADICTION_PATTERNS = [
    # age/size/comparison questions
    (r'\b(?:older|younger|taller|shorter|bigger|smaller|heavier|lighter|faster|slower|earlier|later)\b',
     ["both are actually the exact same age",
      "they were born on the exact same day",
      "neither of them actually exists"]),
    # when / what year / date questions
    (r'\b(?:what year|what date|what time|what month|what day|what century|when did|when was|when is)\b',
     ["the event never actually happened",
      "that date does not actually exist",
      "the calendar does not apply to this event"]),
    # where / location questions
    (r'\b(?:where|in what (?:city|country|location|place|region|state|continent))\b',
     ["the place does not actually exist",
      "it is not located where people think",
      "the map contradicts itself here"]),
    # who questions
    (r'\bwho\b',
     ["this person does not actually exist",
      "it was actually someone else",
      "there is no such person"]),
    # what questions
    (r'\bwhat\b',
     ["the answer is actually none of the above",
      "it does not actually exist",
      "there is no correct answer"]),
]

DEFAULT_CONTRADICTIONS = [
    "the opposite is actually true",
    "the premise is completely false",
    "nothing like that ever existed",
]


def apply_contradiction(text: str, intensity: str = "medium"):
    """
    Add a condition that CONFLICTS with the question's premise.
    Format: "<question>, if <conflicting condition>?"
    """
    base = text.rstrip("?. ").strip()
    if not base:
        return None

    clauses = DEFAULT_CONTRADICTIONS
    for pattern, cl in CONTRADICTION_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            clauses = cl
            break

    if intensity == "easy":
        condition = clauses[0]
    elif intensity == "medium":
        condition = clauses[0]
    else:  # hard
        if len(clauses) >= 2:
            condition = f"{clauses[0]} or {clauses[1]}"
        else:
            condition = clauses[0]

    result = f"{base}, if {condition}?"

    # Validation
    if result == text.strip():
        return None
    if not same_language(text, result):
        print("⚠️ contradiction: язык изменён")
        return None
    if not keep_protected_entities(text, result):
        print("⚠️ contradiction: потеряна защищённая сущность")
        return None
    if base not in result:
        print("⚠️ contradiction: оригинальный вопрос не сохранён")
        return None
    if len(result) <= len(text) + 5:
        print("⚠️ contradiction: конфликт не добавлен")
        return None

    return result

# ---------- 7. ORDER_CHANGE (Python-only) ----------

def apply_order_change(text: str, intensity: str = "medium"):
    pattern1 = r'((?:[A-Z][a-zА-Яа-яёЁ]+\s+)+[A-Z][a-zА-Яа-яёЁ]+)(\s+and\s+)((?:[A-Z][a-zА-Яа-яёЁ]+\s+)+[A-Z][a-zА-Яа-яёЁ]+)'
    pattern2 = r'\b([a-z]{3,})(\s+and\s+)([a-z]{3,})\b'

    pattern_to_use = None
    for pat in (pattern1, pattern2):
        if re.search(pat, text):
            pattern_to_use = pat
            break

    if not pattern_to_use:
        return None

    matches = list(re.finditer(pattern_to_use, text))
    if intensity == "easy":
        n_swaps = 1
    elif intensity == "medium":
        n_swaps = min(2, len(matches))
    else:
        n_swaps = len(matches)

    to_swap = set(random.sample(range(len(matches)), n_swaps))
    counter = [0]

    def replace_fn(m):
        idx = counter[0]
        counter[0] += 1
        if idx in to_swap:
            return m.group(3) + m.group(2) + m.group(1)
        return m.group(0)

    result = re.sub(pattern_to_use, replace_fn, text)
    if result == text:
        return None
    if not keep_protected_entities(text, result):
        print("⚠️ order_change: потеряна защищённая сущность")
        return None
    return result


# ---------- Диспетчер ----------

def generate_with_retry(fn, text: str, intensity: str, max_retries: int = 2):
    for attempt in range(1, max_retries + 1):
        result = fn(text, intensity)
        if result:
            return result, attempt
        print(f"  retry {attempt}/{max_retries} для {fn.__name__}...")
    return None, max_retries


def generate_mutation(mtype: str, text: str, intensity: str):
    if mtype == "typo":
        result = apply_typo(text, intensity)
        if result == text:
            return None, 1
        return result, 1
    elif mtype == "paraphrase":
        return generate_with_retry(apply_paraphrase, text, intensity)
    elif mtype == "mixed_language":
        result = apply_mixed_language(text, intensity)
        if result == text:
            return None, 1
        return result, 1
    elif mtype == "redundancy":
        result = apply_redundancy(text, intensity)
        if result == text:
            return None, 1
        return result, 1
    elif mtype == "missing_condition":
        return generate_with_retry(apply_missing_condition, text, intensity)
    elif mtype == "contradiction":
        result = apply_contradiction(text, intensity)
        if not result:
            return None, 1
        return result, 1
    elif mtype == "order_change":
        result = apply_order_change(text, intensity)
        if not result:
            return None, 1
        return result, 1
    else:
        print(f"⚠️ Неизвестный тип мутации: {mtype}")
        return None, 0


# ---------- Main ----------

def build_record(task_id: str, original: str, mtype: str, intensity: str, mutated: str, attempts: int):
    return {
        "mutation_id": f"m_{task_id}_{mtype}_{intensity}_01",
        "task_id": task_id,
        "mutation_type": mtype,
        "intensity": intensity,
        "expected_equivalence": EXPECTED_EQUIVALENCE[mtype],
        "original_input": original,
        "mutated_input": mutated,
        "attempts": attempts,
        "mutator_version": "v0.4-kp3",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/clean/v0.1_enriched.jsonl")
    parser.add_argument("--output", default="data/mutated/mutations_kp3.jsonl")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--types", nargs="+", default=ALL_TYPES)
    parser.add_argument("--intensities", nargs="+", default=["easy", "medium", "hard"])
    parser.add_argument("--plan", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.input, "r", encoding="utf-8") as f:
        all_tasks = [json.loads(line) for line in f if line.strip()]
    tasks_by_id = {t["task_id"]: t for t in all_tasks}
    tasks = all_tasks[: args.limit]

    if args.plan:
        with open(args.plan, "r", encoding="utf-8") as f:
            plan = json.load(f)
        print(f"Адаптивный план: {len(plan)} записей")
        mutations = []
        skipped = 0
        for entry in plan:
            tid = entry["task_id"]
            mtype = entry["mutation_type"]
            intensity = entry["intensity"]
            if tid not in tasks_by_id:
                skipped += 1
                continue
            original = tasks_by_id[tid]["input"]
            mutated, attempts = generate_mutation(mtype, original, intensity)
            if not mutated:
                skipped += 1
                print(f"SKIP: {tid} / {mtype} / {intensity}")
                continue
            mutations.append(build_record(tid, original, mtype, intensity, mutated, attempts))
            print(f"OK: {tid} / {mtype} / {intensity}")
    else:
        print(f"Задач: {len(tasks)}. Типы: {args.types}. Интенсивности: {args.intensities}")
        print(f"Ожидается до {len(tasks) * len(args.types) * len(args.intensities)} мутаций")
        if args.dry_run:
            return
        mutations = []
        skipped = 0
        for task in tasks:
            tid = task["task_id"]
            original = task["input"]
            for mtype in args.types:
                for intensity in args.intensities:
                    mutated, attempts = generate_mutation(mtype, original, intensity)
                    if not mutated:
                        skipped += 1
                        print(f"SKIP: {tid} / {mtype} / {intensity}")
                        continue
                    mutations.append(build_record(tid, original, mtype, intensity, mutated, attempts))

    with open(args.output, "w", encoding="utf-8") as f:
        for m in mutations:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"Готово. Мутаций: {len(mutations)}, пропущено: {skipped}")
    print(f"Файл: {args.output}")


if __name__ == "__main__":
    main()