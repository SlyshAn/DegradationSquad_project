from __future__ import annotations

import ast
import json
import operator
import os
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_gigachat.chat_models import GigaChat
from langgraph.graph import END, START, StateGraph

from analyst.llm_judge import check_answer_is_correct

load_dotenv()

# ==========================================
# ШАГ 1: РЕАЛЬНЫЕ ИНСТРУМЕНТЫ АГЕНТА
# ==========================================

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval_ast(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval_ast(node.left), _safe_eval_ast(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval_ast(node.operand))
    raise ValueError("Unsupported math expression")


@tool
def calculate_expression(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression like '15 * 4 + 120' or '(2013 - 1986)'."""
    try:
        cleaned = re.sub(r"[^0-9+\-*/().\s]", "", expression).strip()
        if not cleaned:
            return "Calculation error: empty expression"
        tree = ast.parse(cleaned, mode="eval")
        result = _safe_eval_ast(tree.body)
        return str(result)
    except Exception as e:
        return f"Calculation error: {e}"


@tool
@tool
def search_wikipedia(query: str) -> str:
    """Search English Wikipedia for factual information about people, places, movies, bands, events, or concepts."""
    headers = {"User-Agent": "DegradationSquadEval/1.0 (student research project)"}
    wiki_api = "https://" + "en.wikipedia.org" + "/w/api.php"
    try:
        q_encoded = urllib.parse.quote(query.strip())
        search_url = (
            "https://" + "en.wikipedia.org/w/api.php?action=query&list=search"
            f"&srsearch={q_encoded}&srlimit=3&format=json&utf8=1"
        )

        req = urllib.request.Request(search_url, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        hits = data.get("query", {}).get("search", [])
        if not hits:
            return f"No Wikipedia results found for '{query}'."

        snippets = []
        for hit in hits[:2]:
            title = hit["title"]
            snippet = re.sub(r"<[^>]+>", "", hit.get("snippet", ""))
            summary_url = (
                "https://" + "en.wikipedia.org/w/api.php?action=query&prop=extracts"
                f"&exintro=1&explaintext=1&exsentences=4&titles={urllib.parse.quote(title)}&format=json"
            )

            try:
                s_req = urllib.request.Request(summary_url, headers=headers)
                with urllib.request.urlopen(s_req, timeout=15) as s_resp:
                    s_data = json.loads(s_resp.read().decode("utf-8"))
                pages = s_data.get("query", {}).get("pages", {})
                extract = next(iter(pages.values())).get("extract", "").strip()
            except Exception:
                extract = ""

            text_block = extract if extract else snippet
            snippets.append(f"[{title}]: {text_block[:700]}")

        return "\n\n".join(snippets)
    except Exception as e:
        return f"Wikipedia search error: {e}"


TOOLS = [calculate_expression, search_wikipedia]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

# ==========================================
# ШАГ 2: ИНИЦИАЛИЗАЦИЯ GIGACHAT И LANGGRAPH
# ==========================================

MODEL_NAME = os.getenv("GIGACHAT_MODEL", "GigaChat-2-Pro")
TEMPERATURE = 0.0
MAX_AGENT_STEPS = 8

base_llm = GigaChat(
    credentials=os.getenv("GIGACHAT_CREDENTIALS"),
    verify_ssl_certs=False,
    model=MODEL_NAME,
    temperature=TEMPERATURE,
    timeout=90,
)
llm_with_tools = base_llm.bind_tools(TOOLS)


class AgentState(TypedDict):
    messages: list


def invoke_llm_with_retry(messages: list, max_retries: int = 3):
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            return llm_with_tools.invoke(messages)
        except Exception as e:
            last_err = e
            wait_sec = 2 * attempt
            print(f"  [retry {attempt}/{max_retries}] Ошибка API GigaChat: {e}. Ждем {wait_sec}с...")
            time.sleep(wait_sec)
    raise RuntimeError(f"GigaChat failed after {max_retries} retries: {last_err}")


def agent_node(state: AgentState):
    sys_instruction = SystemMessage(
        content=(
            "You are a precise factual QA assistant. "
            "Use 'search_wikipedia' to look up facts, entities, dates, and comparisons. "
            "Use 'calculate_expression' for arithmetic calculations. "
            "Give a concise, direct final answer in English (e.g., 'yes', 'no', or the exact entity/date/value) "
            "without unnecessary explanations."
        )
    )
    response = invoke_llm_with_retry([sys_instruction] + state["messages"])
    return {"messages": state["messages"] + [response]}


def tools_node(state: AgentState):
    last_message = state["messages"][-1]
    new_messages = list(state["messages"])

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        for call in last_message.tool_calls:
            tool_name = call.get("name", "")
            tool_args = call.get("args", {})
            tool_id = call.get("id", "call_0")

            tool_fn = TOOLS_BY_NAME.get(tool_name)
            if tool_fn is None:
                output = f"Unknown tool: {tool_name}"
            else:
                try:
                    if isinstance(tool_args, str):
                        first_arg = next(iter(tool_fn.args.keys()))
                        tool_args = {first_arg: tool_args}
                    output = str(tool_fn.invoke(tool_args))
                except Exception as e:
                    output = f"Tool execution error: {e}"

            new_messages.append(
                ToolMessage(content=output, tool_call_id=tool_id, name=tool_name)
            )

    return {"messages": new_messages}


def should_continue(state: AgentState):
    messages = state["messages"]
    if len(messages) >= MAX_AGENT_STEPS:
        return END
    last_message = messages[-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return END


workflow = StateGraph(AgentState)
workflow.add_node("agent", agent_node)
workflow.add_node("tools", tools_node)
workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", "__end__": END})
workflow.add_edge("tools", "agent")
agent_graph = workflow.compile()

# ==========================================
# ШАГ 3: ТЕЛЕМЕТРИЯ И ФОРМАТ RUNLOG (schemas.py)
# ==========================================


def calculate_cost(usage_metadata: dict) -> float:
    PRICE_INPUT_1M_USD = 0.20
    PRICE_OUTPUT_1M_USD = 0.20
    if not usage_metadata:
        return 0.0
    input_tokens = usage_metadata.get("input_tokens", 0) or 0
    output_tokens = usage_metadata.get("output_tokens", 0) or 0
    return round(
        ((input_tokens / 1_000_000) * PRICE_INPUT_1M_USD)
        + ((output_tokens / 1_000_000) * PRICE_OUTPUT_1M_USD),
        6,
    )


def parse_trajectory(messages: list) -> list[dict]:
    trajectory = []
    for msg in messages:
        msg_dump = {"role": getattr(msg, "type", "unknown"), "content": str(msg.content or "")}
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            msg_dump["tool_calls"] = msg.tool_calls
        if hasattr(msg, "tool_call_id") and msg.tool_call_id:
            msg_dump["tool_call_id"] = msg.tool_call_id
        trajectory.append(msg_dump)
    return trajectory


def run_agent_session(prompt_text: str) -> dict:
    start_time = time.perf_counter()
    try:
        state = agent_graph.invoke({"messages": [HumanMessage(content=prompt_text)]})
        messages = state["messages"]
    except Exception as e:
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        return {
            "steps_count": 0,
            "latency_ms": latency_ms,
            "tokens_in": 0,
            "tokens_out": 0,
            "cost_usd": 0.0,
            "trajectory": [{"role": "error", "content": str(e)}],
            "final_output": "",
        }

    latency_ms = int((time.perf_counter() - start_time) * 1000)
    steps_count = len(messages)

    tokens_in = 0
    tokens_out = 0
    for msg in messages:
        usage = getattr(msg, "usage_metadata", None) or {}
        if not usage and hasattr(msg, "response_metadata"):
            token_usage = (msg.response_metadata or {}).get("token_usage", {})
            usage = {
                "input_tokens": token_usage.get("prompt_tokens", 0),
                "output_tokens": token_usage.get("completion_tokens", 0),
            }
        tokens_in += int(usage.get("input_tokens", 0) or 0)
        tokens_out += int(usage.get("output_tokens", 0) or 0)

    cost_usd = calculate_cost({"input_tokens": tokens_in, "output_tokens": tokens_out})
    trajectory = parse_trajectory(messages)

    final_output = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            final_output = str(msg.content).strip()
            break

    return {
        "steps_count": steps_count,
        "latency_ms": latency_ms,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": cost_usd,
        "trajectory": trajectory,
        "final_output": final_output,
    }


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    done.add(json.loads(line)["run_id"])
                except Exception:
                    pass
    return done


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def collect_mutations() -> list[dict]:
    """Собирает валидные (эквивалентные) мутации из combined_manual.jsonl и mutations.jsonl без дублей."""
    items: list[dict] = []
    seen_texts: set[tuple[str, str]] = set()

    # 1. Приоритет: валидированные эквивалентные мутации из combined_manual.jsonl (6 типов шума)
    combined_path = Path("data/calibration/combined_manual.jsonl")
    if combined_path.exists():
        for idx, row in enumerate(load_jsonl(combined_path)):
            if row.get("manual_verdict") != "equivalent":
                continue
            text = (row.get("mutated") or row.get("mutated_input") or "").strip()
            task_id = row["task_id"]
            if not text or (task_id, text) in seen_texts:
                continue
            seen_texts.add((task_id, text))
            m_type = row.get("mutation_type", "unknown")
            # В combined_manual нет поля intensity, проставляем стандартное значение
            intensity = row.get("intensity") or ("easy" if m_type in ("paraphrase", "reorder") else "medium")
            raw_id = row.get("mutation_id", f"comb_{idx}")
            unique_id = f"{raw_id}_{m_type}_{idx}"
            items.append({
                "mutation_id": unique_id,
                "task_id": task_id,
                "mutation_type": m_type,
                "intensity": intensity,
                "mutated_input": text,
            })

    # 2. Добавляем мутации из data/mutated/mutations.jsonl (исключая сломанные шаблоны)
    mutated_path = Path("data/mutated/mutations.jsonl")
    if mutated_path.exists():
        for idx, row in enumerate(load_jsonl(mutated_path)):
            text = (row.get("mutated_input") or row.get("mutated") or "").strip()
            task_id = row["task_id"]
            # Отсеиваем артефакт промпта вида "(без указания important уточнения...)"
            if not text or "(без указания" in text or (task_id, text) in seen_texts:
                continue
            seen_texts.add((task_id, text))
            items.append({
                "mutation_id": row.get("mutation_id", f"mut_{idx}"),
                "task_id": task_id,
                "mutation_type": row.get("mutation_type", "unknown"),
                "intensity": row.get("intensity", "medium"),
                "mutated_input": text,
            })

    return items


# ==========================================
# ШАГ 4: СКВОЗНОЙ ПРОГОН (CLEAN + MUTATED)
# ==========================================


def run_pipeline():
    if not os.getenv("GIGACHAT_CREDENTIALS"):
        raise SystemExit("ОШИБКА: Не найдена переменная GIGACHAT_CREDENTIALS в .env!")

    clean_path = Path("data/clean/v0.1_enriched.jsonl")
    if not clean_path.exists():
        raise SystemExit(f"Не найден файл чистого датасета: {clean_path}")

    clean_tasks = load_jsonl(clean_path)
    mutations = collect_mutations()
    expected_map = {row["task_id"]: row.get("expected_output", "") for row in clean_tasks}

    baseline_out = Path("data/logs/baseline.jsonl")
    mutated_out = Path("data/logs/mutated.jsonl")

    # --- 1. ПРОГОН BASELINE (ЧИСТЫЕ ЗАДАЧИ) ---
    done_clean = load_completed_ids(baseline_out)
    print(f"=== 1/2. BASELINE ПРОГОН ({len(clean_tasks)} задач, уже готово: {len(done_clean)}) ===")

    for idx, task in enumerate(clean_tasks, 1):
        task_id = task["task_id"]
        run_id = f"{task_id}_clean"
        if run_id in done_clean:
            continue

        prompt_text = task["input"]
        expected = task.get("expected_output", "")
        print(f"[{idx}/{len(clean_tasks)}] Clean {task_id}...")

        res = run_agent_session(prompt_text)
        try:
            is_correct = bool(check_answer_is_correct(res["final_output"], expected))
        except Exception as e:
            print(f"  [judge warning] {e}")
            is_correct = expected.strip().lower() in res["final_output"].strip().lower()

        record = {
            "run_id": run_id,
            "mutation_id": run_id,
            "task_id": task_id,
            "agent": "langgraph",
            "mutation_type": "clean",
            "intensity": "none",
            "input": prompt_text,
            "output": res["final_output"],
            "expected_output": expected,
            "correct": is_correct,
            "steps": res["steps_count"],
            "trajectory": res["trajectory"],
            "tokens_in": res["tokens_in"],
            "tokens_out": res["tokens_out"],
            "cost_usd": res["cost_usd"],
            "latency_ms": res["latency_ms"],
            "model_version": MODEL_NAME,
            "temperature": TEMPERATURE,
            "seed": 42,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        append_jsonl(baseline_out, record)

    # --- 2. ПРОГОН MUTATED (ЗАШУМЛЕННЫЕ ЗАДАЧИ) ---
    done_mut = load_completed_ids(mutated_out)
    print(f"\n=== 2/2. MUTATED ПРОГОН ({len(mutations)} мутаций, уже готово: {len(done_mut)}) ===")

    for idx, mut in enumerate(mutations, 1):
        mut_id = mut["mutation_id"]
        task_id = mut["task_id"]
        if mut_id in done_mut:
            continue

        prompt_text = mut["mutated_input"]
        expected = expected_map.get(task_id, "")
        m_type = mut.get("mutation_type", "unknown")
        intensity = mut.get("intensity", "unknown")
        print(f"[{idx}/{len(mutations)}] Mutated {mut_id} ({m_type}/{intensity})...")

        res = run_agent_session(prompt_text)
        try:
            is_correct = bool(check_answer_is_correct(res["final_output"], expected))
        except Exception as e:
            print(f"  [judge warning] {e}")
            is_correct = expected.strip().lower() in res["final_output"].strip().lower()

        record = {
            "run_id": mut_id,
            "mutation_id": mut_id,
            "task_id": task_id,
            "agent": "langgraph",
            "mutation_type": m_type,
            "intensity": intensity,
            "input": prompt_text,
            "output": res["final_output"],
            "expected_output": expected,
            "correct": is_correct,
            "steps": res["steps_count"],
            "trajectory": res["trajectory"],
            "tokens_in": res["tokens_in"],
            "tokens_out": res["tokens_out"],
            "cost_usd": res["cost_usd"],
            "latency_ms": res["latency_ms"],
            "model_version": MODEL_NAME,
            "temperature": TEMPERATURE,
            "seed": 42,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        append_jsonl(mutated_out, record)

    print("\n=== ПРОГОН ЗАВЕРШЕН! ===")
    print(f"Baseline логи: {baseline_out}")
    print(f"Mutated логи:  {mutated_out}")
    print("\nЗапускай скрипт Аналитика:")
    print(
        "python scripts/run_analysis.py --format jsonl "
        "--baseline data/logs/baseline.jsonl --logs data/logs/mutated.jsonl"
    )


if __name__ == "__main__":
    run_pipeline()


