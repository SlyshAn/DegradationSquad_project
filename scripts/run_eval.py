    from __future__ import annotations

import ast
import json
import operator
import os
import re
import time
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
# ШАГ 1: ЛОКАЛЬНЫЙ КОНТЕКСТ HOTPOTQA И ИНСТРУМЕНТЫ
# ==========================================

CONTEXT_BY_TASK: dict[str, list[tuple[str, str]]] = {}
CURRENT_TASK_ID: str = ""

def format_context_entries(raw_ctx) -> list[tuple[str, str]]:
    """Приводит поле context / context_docs к списку пар (заголовок, текст параграфа)."""
    if not raw_ctx:
        return []
    entries: list[tuple[str, str]] = []
    if isinstance(raw_ctx, str):
        entries.append(("Context", raw_ctx.strip()))
    elif isinstance(raw_ctx, dict):
        titles = raw_ctx.get("title", [])
        sentences_list = raw_ctx.get("sentences", [])
        if titles and sentences_list:
            for t, sents in zip(titles, sentences_list):
                text = " ".join(sents) if isinstance(sents, list) else str(sents)
                entries.append((str(t), text.strip()))
        else:
            for k, v in raw_ctx.items():
                text = " ".join(v) if isinstance(v, list) else str(v)
                entries.append((str(k), text.strip()))
    elif isinstance(raw_ctx, list):
        for idx, item in enumerate(raw_ctx, 1):
            if isinstance(item, str):
                entries.append((f"Paragraph {idx}", item.strip()))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                title = str(item[0])
                body = " ".join(item[1]) if isinstance(item[1], list) else str(item[1])
                entries.append((title, body.strip()))
            elif isinstance(item, dict):
                title = str(item.get("title") or f"Paragraph {idx}")
                body = item.get("text") or item.get("content") or item.get("sentences") or ""
                if isinstance(body, list):
                    body = " ".join(body)
                entries.append((title, str(body).strip()))
    return [(t, b) for t, b in entries if b]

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
def search_context(query: str) -> str:
    """Search local HotpotQA reference documents for facts about people, places, movies, bands, dates, or events."""
    entries = CONTEXT_BY_TASK.get(CURRENT_TASK_ID, [])
    if not entries:
        return "No local context paragraphs provided for this task. Answer using your factual knowledge."

    q_words = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored = []
    for title, text in entries:
        doc_words = set(re.findall(r"[a-z0-9]+", f"{title} {text}".lower()))
        overlap = len(q_words & doc_words)
        scored.append((overlap, title, text))

    scored.sort(key=lambda x: x[0], reverse=True)
    # Возвращаем топ-3 релевантных параграфа (обычно в HotpotQA их 2-10, этого хватает для multi-hop)
    top_docs = [f"[{title}]: {text}" for _, title, text in scored[:3]]
    return "\n\n".join(top_docs)

TOOLS = [calculate_expression, search_context]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

# ==========================================
# ШАГ 2: ИНИЦИАЛИЗАЦИЯ GIGACHAT И АГЕНТОВ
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

def invoke_with_retry(model_obj, messages: list, max_retries: int = 3):
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            return model_obj.invoke(messages)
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
            "Always call 'search_context' first to read the reference paragraphs for the question. "
            "Use 'calculate_expression' for arithmetic calculations if needed. "
            "Give a concise, direct final answer in English (e.g., 'yes', 'no', or the exact entity/date/value) "
            "without unnecessary explanations."
        )
    )
    response = invoke_with_retry(llm_with_tools, [sys_instruction] + state["messages"])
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
# ШАГ 3: ТЕЛЕМЕТРИЯ И ЗАПУСК ОБОИХ АГЕНТОВ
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

def extract_tokens(messages: list) -> tuple[int, int]:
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
    return tokens_in, tokens_out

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

def run_langgraph_session(prompt_text: str, task_id: str) -> dict:
    """Основной агент: LangGraph + локальный поиск по контексту HotpotQA."""
    global CURRENT_TASK_ID
    CURRENT_TASK_ID = task_id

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
    tokens_in, tokens_out = extract_tokens(messages)
    cost_usd = calculate_cost({"input_tokens": tokens_in, "output_tokens": tokens_out})
    trajectory = parse_trajectory(messages)

    final_output = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            final_output = str(msg.content).strip()
            break

    return {
        "steps_count": len(messages),
        "latency_ms": latency_ms,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": cost_usd,
        "trajectory": trajectory,
        "final_output": final_output,
    }

def run_zeroshot_session(prompt_text: str) -> dict:
    """Baseline-агент (zero-shot LLM): чистый GigaChat без инструментов."""
    start_time = time.perf_counter()
    sys_msg = SystemMessage(
        content=(
            "You are a precise factual QA assistant. "
            "Answer the question concisely in English (e.g., 'yes', 'no', or the exact entity/date/value) "
            "using your internal knowledge, without unnecessary explanations."
        )
    )
    user_msg = HumanMessage(content=prompt_text)
    try:
        response = invoke_with_retry(base_llm, [sys_msg, user_msg])
        messages = [user_msg, response]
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
    tokens_in, tokens_out = extract_tokens(messages)
    cost_usd = calculate_cost({"input_tokens": tokens_in, "output_tokens": tokens_out})
    final_output = str(response.content or "").strip()

    return {
        "steps_count": len(messages),
        "latency_ms": latency_ms,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": cost_usd,
        "trajectory": parse_trajectory(messages),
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

def collect_kp3_mutations() -> list[dict]:
    """Загружает актуальные мутации к КП3, подменяя старые contradiction на v2."""
    full_path = Path("data/mutated/mutations_kp3_full.jsonl")
    contra_v2_path = Path("data/mutated/mutations_kp3_contradictions_v2.jsonl")

    contra_v2_map: dict[str, dict] = {}
    if contra_v2_path.exists():
        for row in load_jsonl(contra_v2_path):
            contra_v2_map[row["mutation_id"]] = row

    items: list[dict] = []
    if full_path.exists():
        for row in load_jsonl(full_path):
            mid = row["mutation_id"]
            if mid in contra_v2_map:
                row = contra_v2_map[mid]
            items.append(row)
    else:
        fallback = Path("data/mutated/mutations.jsonl")
        if fallback.exists():
            items = load_jsonl(fallback)
    return items

# ==========================================
# ШАГ 4: СКВОЗНОЙ ПРОГОН (LANGGRAPH + ZERO-SHOT)
# ==========================================

def run_pipeline():
    if not os.getenv("GIGACHAT_CREDENTIALS"):
        raise SystemExit("ОШИБКА: Не найдена переменная GIGACHAT_CREDENTIALS в .env!")

    clean_path = Path("data/clean/v0.1_enriched.jsonl")
    if not clean_path.exists():
        raise SystemExit(f"Не найден файл чистого датасета: {clean_path}")

    clean_tasks = load_jsonl(clean_path)

    # Загружаем параграфы контекста HotpotQA (поддерживаем оба ключа: context и context_docs)
    tasks_with_ctx = 0
    for row in clean_tasks:
        raw_ctx = row.get("context") or row.get("context_docs")
        parsed = format_context_entries(raw_ctx)
        CONTEXT_BY_TASK[row["task_id"]] = parsed
        if parsed:
            tasks_with_ctx += 1

    print(f"Загружено {len(clean_tasks)} чистых задач (с локальным контекстом: {tasks_with_ctx}/{len(clean_tasks)}).")
    if tasks_with_ctx == 0:
        print("ВНИМАНИЕ: В v0.1_enriched.jsonl пока нет поля context/context_docs! Агент будет отвечать без контекста.")

    mutations = collect_kp3_mutations()
    expected_map = {row["task_id"]: row.get("expected_output", "") for row in clean_tasks}

    # Выходные файлы:
    # 1) Основной агент (langgraph + local context)
    lg_baseline_out = Path("data/logs/baseline.jsonl")
    lg_mutated_out = Path("data/logs/mutated.jsonl")
    # 2) Zero-shot baseline агент (без инструментов, для сравнения)
    zs_baseline_out = Path("data/logs/zeroshot_baseline.jsonl")
    zs_mutated_out = Path("data/logs/zeroshot_mutated.jsonl")

    # --- 1. CLEAN ПРОГОН (ОБА АГЕНТА) ---
    done_lg_clean = load_completed_ids(lg_baseline_out)
    done_zs_clean = load_completed_ids(zs_baseline_out)
    print(f"\n=== 1/2. CLEAN ПРОГОН ({len(clean_tasks)} задач) ===")

    for idx, task in enumerate(clean_tasks, 1):
        task_id = task["task_id"]
        prompt_text = task["input"]
        expected = task.get("expected_output", "")

        # 1a. LangGraph + local context
        lg_run_id = f"{task_id}_clean"
        if lg_run_id not in done_lg_clean:
            print(f"[{idx}/{len(clean_tasks)}] [langgraph] Clean {task_id}...")
            res = run_langgraph_session(prompt_text, task_id)
            try:
                is_correct = bool(check_answer_is_correct(res["final_output"], expected))
            except Exception:
                is_correct = expected.strip().lower() in res["final_output"].strip().lower()

            append_jsonl(lg_baseline_out, {
                "run_id": lg_run_id,
                "mutation_id": lg_run_id,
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
            })

        # 1b. Zero-shot baseline
        zs_run_id = f"{task_id}_clean_zs"
        if zs_run_id not in done_zs_clean:
            print(f"[{idx}/{len(clean_tasks)}] [zero_shot] Clean {task_id}...")
            res_zs = run_zeroshot_session(prompt_text)
            try:
                is_correct_zs = bool(check_answer_is_correct(res_zs["final_output"], expected))
            except Exception:
                is_correct_zs = expected.strip().lower() in res_zs["final_output"].strip().lower()

            append_jsonl(zs_baseline_out, {
                "run_id": zs_run_id,
                "mutation_id": zs_run_id,
                "task_id": task_id,
                "agent": "zero_shot",
                "mutation_type": "clean",
                "intensity": "none",
                "input": prompt_text,
                "output": res_zs["final_output"],
                "expected_output": expected,
                "correct": is_correct_zs,
                "steps": res_zs["steps_count"],
                "trajectory": res_zs["trajectory"],
                "tokens_in": res_zs["tokens_in"],
                "tokens_out": res_zs["tokens_out"],
                "cost_usd": res_zs["cost_usd"],
                "latency_ms": res_zs["latency_ms"],
                "model_version": MODEL_NAME,
                "temperature": TEMPERATURE,
                "seed": 42,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

    # --- 2. MUTATED ПРОГОН (ОБА АГЕНТА) ---
    done_lg_mut = load_completed_ids(lg_mutated_out)
    done_zs_mut = load_completed_ids(zs_mutated_out)
    print(f"\n=== 2/2. MUTATED ПРОГОН ({len(mutations)} мутаций) ===")

    for idx, mut in enumerate(mutations, 1):
        mut_id = mut["mutation_id"]
        task_id = mut["task_id"]
        prompt_text = mut["mutated_input"]
        expected = expected_map.get(task_id, "")
        m_type = mut.get("mutation_type", "unknown")
        intensity = mut.get("intensity", "unknown")

        # 2a. LangGraph + local context
        if mut_id not in done_lg_mut:
            print(f"[{idx}/{len(mutations)}] [langgraph] {mut_id} ({m_type}/{intensity})...")
            res = run_langgraph_session(prompt_text, task_id)
            try:
                is_correct = bool(check_answer_is_correct(res["final_output"], expected))
            except Exception:
                is_correct = expected.strip().lower() in res["final_output"].strip().lower()

            append_jsonl(lg_mutated_out, {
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
            })

        # 2b. Zero-shot baseline
        zs_mut_id = f"{mut_id}_zs"
        if zs_mut_id not in done_zs_mut:
            print(f"[{idx}/{len(mutations)}] [zero_shot] {mut_id} ({m_type}/{intensity})...")
            res_zs = run_zeroshot_session(prompt_text)
            try:
                is_correct_zs = bool(check_answer_is_correct(res_zs["final_output"], expected))
            except Exception:
                is_correct_zs = expected.strip().lower() in res_zs["final_output"].strip().lower()

            append_jsonl(zs_mutated_out, {
                "run_id": zs_mut_id,
                "mutation_id": zs_mut_id,
                "task_id": task_id,
                "agent": "zero_shot",
                "mutation_type": m_type,
                "intensity": intensity,
                "input": prompt_text,
                "output": res_zs["final_output"],
                "expected_output": expected,
                "correct": is_correct_zs,
                "steps": res_zs["steps_count"],
                "trajectory": res_zs["trajectory"],
                "tokens_in": res_zs["tokens_in"],
                "tokens_out": res_zs["tokens_out"],
                "cost_usd": res_zs["cost_usd"],
                "latency_ms": res_zs["latency_ms"],
                "model_version": MODEL_NAME,
                "temperature": TEMPERATURE,
                "seed": 42,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

    print("\n=== ПРОГОН ЗАВЕРШЕН! ===")
    print(f"1. LangGraph + Context: {lg_baseline_out} и {lg_mutated_out}")
    print(f"2. Zero-Shot Baseline:  {zs_baseline_out} и {zs_mutated_out}")

if __name__ == "__main__":
    run_pipeline()
