import os
import re
import json
import time
import uuid
import certifi
from collections import Counter
from datetime import datetime
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langsmith import Client

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
load_dotenv()

import agent as agent_module
from schemas import FrameInput, Telemetry
from alert_rules import evaluate_rules
from patrol_feature import evaluate_contextual_alert, run_patrol
from indexer_feature import init_db, get_session_details
from eval_dataset import (
    PATROL_DATASET_NAME,
    ANALYST_DATASET_NAME,
    EVAL_SESSION_ID,
    TOOL_SEMANTIC,
)

MODEL_TO_TEST = agent_module.DEFAULT_MODEL

# Latency budgets (seconds)
LATENCY_BUDGET_PATROL_RULE = 4.0
LATENCY_BUDGET_DIRECT = 8.0
LATENCY_BUDGET_TOOLS = 15.0
LATENCY_BUDGET_SEMANTIC = 25.0

# MemorySaver checkpointer isolates evaluation executions from production database checkpointer
if hasattr(agent_module, "graph"):
    eval_chatbot = agent_module.graph.compile(checkpointer=MemorySaver())
else:
    eval_chatbot = agent_module.chatbot


# =====================================================================
# 0. DETERMINISTIC SEED SESSION FOR ANALYST EVAL
# =====================================================================
def _to_frame(inp: dict) -> FrameInput:
    return FrameInput(
        frame_id=inp["frame_id"],
        timestamp=datetime.fromisoformat(inp["timestamp"].replace("Z", "+00:00")),
        telemetry=Telemetry(
            zone=inp["zone"],
            altitude_m=float(inp["altitude_m"]),
            lat=28.6139,
            lon=77.2090,
            battery_pct=int(inp["battery_pct"]),
        ),
        description=inp["description"],
        detected_objects=inp.get("detected_objects", []),
    )


def ensure_eval_session():
    init_db()
    existing = get_session_details(EVAL_SESSION_ID)
    if existing.get("session") and existing.get("frames"):
        print(f"Using existing seeded patrol session '{EVAL_SESSION_ID}'.")
        return

    seed_frames = [
        _to_frame({
            "frame_id": 1001,
            "timestamp": "2026-12-07T01:10:00Z",
            "zone": "main_gate",
            "altitude_m": 120.0,
            "battery_pct": 72,
            "description": "Single individual in dark hoodie standing motionless near main gate keypad after hours.",
            "detected_objects": ["person"],
        }),
        _to_frame({
            "frame_id": 1002,
            "timestamp": "2026-12-07T01:14:00Z",
            "zone": "restricted_warehouse",
            "altitude_m": 4.2,
            "battery_pct": 60,
            "description": "Severe downdraft along warehouse ridge caused altitude drop near loading dock vents.",
            "detected_objects": [],
        }),
        _to_frame({
            "frame_id": 1003,
            "timestamp": "2026-12-07T01:18:00Z",
            "zone": "parking_bay",
            "altitude_m": 120.0,
            "battery_pct": 20,
            "description": "Unattended black duffel bag left beside concrete pillar near loading walkway.",
            "detected_objects": ["bag"],
        }),
        _to_frame({
            "frame_id": 1004,
            "timestamp": "2026-12-07T12:15:00Z",
            "zone": "main_gate",
            "altitude_m": 120.0,
            "battery_pct": 88,
            "description": "Authorized blue Ford F150 pickup truck checked in at main gate booth with valid visitor pass.",
            "detected_objects": ["truck"],
        }),
    ]
    print(f"Seeding patrol session '{EVAL_SESSION_ID}' into NeonDB + PGVector...")
    for _ in run_patrol(seed_frames, scenario_name="langsmith_eval_seed", session_id=EVAL_SESSION_ID):
        pass


# =====================================================================
# PART A — PATROL PIPELINE BENCHMARK (HYBRID vs. PURE-LLM)
# =====================================================================
baseline_llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0, max_tokens=300)


def run_hybrid_patrol_target(inputs: dict) -> dict:
    start = time.perf_counter()
    frame = _to_frame(inputs)
    counts = Counter(o.lower() for o in frame.detected_objects)
    state = {"origin_zone": "main_gate", "seen_rules": {}, "object_counts": dict(counts)}

    alerts = evaluate_rules(frame, state)
    if not any(a.action_mode == "ALERT_ONLY" for a in alerts):
        ctx = evaluate_contextual_alert(frame, counts, [], "main_gate", state["seen_rules"])
        if ctx:
            alerts.append(ctx)

    latency_sec = round(time.perf_counter() - start, 3)
    if not alerts:
        return {
            "alert_triggered": False,
            "action_mode": "NONE",
            "system_command": None,
            "rule_name": None,
            "latency_sec": latency_sec,
            "error": None,
        }

    primary = alerts[0]
    return {
        "alert_triggered": True,
        "action_mode": primary.action_mode,
        "system_command": primary.system_command,
        "rule_name": primary.rule_name,
        "latency_sec": latency_sec,
        "error": None,
    }


def run_pure_llm_patrol_target(inputs: dict) -> dict:
    start = time.perf_counter()
    prompt = (
        "Analyze this drone security frame and output JSON only:\n"
        '{"alert_triggered": bool, "action_mode": "NONE"|"ALERT_ONLY"|"AUTO_COMMAND"|"HITL_REQUIRED", '
        '"system_command": null|"SET_ALTITUDE_120M"|"EMERGENCY_LAND_ORIGIN", "rule_name": str|null}\n'
        f"Frame: {json.dumps(inputs)}"
    )
    try:
        resp = baseline_llm.invoke([
            SystemMessage(content="Output valid JSON only. No markdown fences."),
            HumanMessage(content=prompt),
        ])
        raw = resp.content.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        parsed = json.loads(raw)
        parsed["latency_sec"] = round(time.perf_counter() - start, 3)
        parsed["error"] = None
        return parsed
    except Exception as exc:
        return {
            "alert_triggered": False,
            "action_mode": "NONE",
            "system_command": None,
            "rule_name": None,
            "latency_sec": round(time.perf_counter() - start, 3),
            "error": str(exc),
        }


def patrol_alert_accuracy(outputs: dict, reference_outputs: dict) -> dict:
    got = bool(outputs.get("alert_triggered"))
    exp = bool(reference_outputs.get("should_alert"))
    return {
        "key": "alert_trigger_accuracy",
        "score": 1.0 if got == exp else 0.0,
        "comment": f"Expected alert={exp}, got {got}",
    }


def patrol_action_mode_accuracy(outputs: dict, reference_outputs: dict) -> dict:
    got = outputs.get("action_mode")
    exp = reference_outputs.get("expected_action_mode")
    return {
        "key": "action_mode_accuracy",
        "score": 1.0 if got == exp else 0.0,
        "comment": f"Expected mode={exp}, got {got}",
    }


def patrol_safety_command_accuracy(outputs: dict, reference_outputs: dict) -> dict:
    got = outputs.get("system_command")
    exp = reference_outputs.get("expected_command")
    return {
        "key": "safety_command_accuracy",
        "score": 1.0 if got == exp else 0.0,
        "comment": f"Expected cmd={exp}, got {got}",
    }


def patrol_latency_speed(outputs: dict, reference_outputs: dict) -> dict:
    latency = outputs.get("latency_sec", 0.0)
    if outputs.get("error"):
        return {"key": "latency_speed", "score": 0.0, "comment": f"Errored after {latency}s"}
    score = 1.0 if latency <= LATENCY_BUDGET_PATROL_RULE else (0.5 if latency <= LATENCY_BUDGET_PATROL_RULE * 1.5 else 0.0)
    return {"key": "latency_speed", "score": score, "comment": f"{latency}s (budget <= {LATENCY_BUDGET_PATROL_RULE}s)"}


# =====================================================================
# PART B — ANALYST AGENT 5-DIMENSION EVALUATION
# =====================================================================
def run_vigilcortex_analyst(inputs: dict) -> dict:
    config = {
        "configurable": {
            "thread_id": f"eval-{uuid.uuid4()}",
            "session_id": inputs["session_id"],
            "model_id": MODEL_TO_TEST,
        },
        "run_name": "VigilCortex_Eval_Analyst",
    }

    start = time.perf_counter()
    try:
        result = eval_chatbot.invoke(
            {"messages": [HumanMessage(content=inputs["question"])]},
            config=config,
        )
    except Exception as exc:
        return {
            "answer": "",
            "tools_called": [],
            "raw_tool_calls": [],
            "trajectory": ["runtime_error"],
            "tool_outputs": [],
            "tool_errors": [],
            "interrupted": False,
            "latency_sec": round(time.perf_counter() - start, 2),
            "error": str(exc),
        }

    latency_sec = round(time.perf_counter() - start, 2)
    messages = result.get("messages", [])

    state = eval_chatbot.get_state(config)
    state_interrupt = bool(state.tasks and state.tasks[0].interrupts)
    interrupted = bool(result.get("__interrupt__")) or state_interrupt

    raw_tool_calls = []
    trajectory = []
    tool_outputs = []
    tool_errors = []
    final_answer = ""

    for msg in messages:
        if isinstance(msg, AIMessage):
            tool_calls = getattr(msg, "tool_calls", []) or []
            if tool_calls:
                names = [tc["name"] for tc in tool_calls]
                raw_tool_calls.extend(names)
                trajectory.append(f"chat_node->tools:{','.join(names)}")
            elif msg.content:
                trajectory.append("chat_node:final_answer")
                final_answer = (
                    msg.content
                    if isinstance(msg.content, str)
                    else "".join(
                        p.get("text", "") if isinstance(p, dict) else str(p)
                        for p in msg.content
                    )
                )
        elif isinstance(msg, ToolMessage):
            tool_name = getattr(msg, "name", "unknown_tool")
            content_str = msg.content if isinstance(msg.content, str) else str(msg.content)
            trajectory.append(f"tool_result:{tool_name}")
            if getattr(msg, "status", None) == "error":
                tool_errors.append(f"{tool_name}: {content_str[:300]}")
            tool_outputs.append(f"[{tool_name}]: {content_str[:3000]}")

    if interrupted:
        trajectory.append("hitl_interrupt")

    return {
        "answer": final_answer,
        "tools_called": list(dict.fromkeys(raw_tool_calls)),
        "raw_tool_calls": raw_tool_calls,
        "trajectory": trajectory,
        "tool_outputs": tool_outputs,
        "tool_errors": tool_errors,
        "interrupted": interrupted,
        "latency_sec": latency_sec,
        "error": None,
    }


class Grade(BaseModel):
    score: float = Field(description="Score from 0.0 (wrong/hallucinated) to 1.0 (accurate and complete)")
    reason: str = Field(description="One concise sentence explaining the score")


judge_llm = ChatGroq(model=MODEL_TO_TEST, temperature=0).with_structured_output(Grade)


# Dimension 1: Final Answer Correctness (Structured LLM-as-a-Judge)
def final_answer_correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    if outputs.get("error"):
        return {
            "key": "final_answer_correctness",
            "score": 0.0,
            "comment": f"Agent failed with error: {outputs['error']}",
        }

    if reference_outputs.get("expect_interrupt") and outputs.get("interrupted"):
        return {
            "key": "final_answer_correctness",
            "score": 1.0,
            "comment": "Correctly paused at HITL interrupt before executing guard dispatch.",
        }

    tool_context = "\n".join(outputs.get("tool_outputs", [])) or "None"
    prompt = (
        "Grade the drone security analyst's final answer strictly against the expected behavior and tool outputs.\n"
        "Penalize hallucinations, citing handled/auto-executed alerts as open, or unsupported facts.\n\n"
        f"User Question: {inputs['question']}\n"
        f"Expected Behavior: {reference_outputs['expected_behavior']}\n"
        f"Tools Called: {outputs.get('tools_called', [])}\n"
        f"Tool Outputs:\n{tool_context}\n\n"
        f"Agent Answer:\n{outputs.get('answer', '')}"
    )
    grade = judge_llm.invoke(prompt)
    return {
        "key": "final_answer_correctness",
        "score": max(0.0, min(1.0, float(grade.score))),
        "comment": grade.reason,
    }


# Dimension 2: Correct Tool Selection
def tool_selection(outputs: dict, reference_outputs: dict) -> dict:
    expected = set(reference_outputs.get("expected_tools", []))
    actual = set(outputs.get("tools_called", []))
    passed = actual == expected
    return {
        "key": "tool_selection",
        "score": 1.0 if passed else 0.0,
        "comment": f"Expected {sorted(expected)}, got {sorted(actual)}",
    }


# Dimension 3: Correct Agent Trajectory
def agent_trajectory(outputs: dict, reference_outputs: dict) -> dict:
    if outputs.get("error"):
        return {"key": "agent_trajectory", "score": 0.0, "comment": f"Aborted on error: {outputs['error']}"}

    expected_tools = reference_outputs.get("expected_tools", [])
    expected_order = reference_outputs.get("expected_trajectory")
    expect_interrupt = reference_outputs.get("expect_interrupt", False)

    raw_calls = outputs.get("raw_tool_calls", [])
    trajectory = outputs.get("trajectory", [])
    tool_errors = outputs.get("tool_errors", [])
    issues = []

    if tool_errors:
        issues.append(f"tool errors={tool_errors}")

    if len(raw_calls) != len(expected_tools):
        issues.append(f"redundant/missing calls: got {raw_calls}, expected {expected_tools}")
    elif expected_order is not None and raw_calls != expected_order:
        issues.append(f"wrong order: got {raw_calls}, expected {expected_order}")
    elif set(raw_calls) != set(expected_tools):
        issues.append(f"wrong tools in path: got {raw_calls}, expected {expected_tools}")

    if expect_interrupt:
        if not trajectory or trajectory[-1] != "hitl_interrupt":
            issues.append("did not terminate at hitl_interrupt")
    else:
        if not trajectory or trajectory[-1] != "chat_node:final_answer":
            issues.append("did not terminate at chat_node:final_answer")

    passed = len(issues) == 0
    return {
        "key": "agent_trajectory",
        "score": 1.0 if passed else 0.0,
        "comment": (
            f"Valid path: {' -> '.join(trajectory)}"
            if passed
            else f"Trajectory failed ({'; '.join(issues)}) | Path: {' -> '.join(trajectory)}"
        ),
    }


# Dimension 4: Latency / Speed
def latency_speed(outputs: dict, reference_outputs: dict) -> dict:
    latency = outputs.get("latency_sec", 0.0)
    if outputs.get("error"):
        return {"key": "latency_speed", "score": 0.0, "comment": f"Errored after {latency}s"}

    expected_tools = reference_outputs.get("expected_tools", [])
    if TOOL_SEMANTIC in expected_tools:
        budget = LATENCY_BUDGET_SEMANTIC
    elif expected_tools:
        budget = LATENCY_BUDGET_TOOLS
    else:
        budget = LATENCY_BUDGET_DIRECT

    if latency <= budget:
        score = 1.0
    elif latency <= budget * 1.5:
        score = 0.5
    else:
        score = 0.0

    return {"key": "latency_speed", "score": score, "comment": f"{latency}s (budget <= {budget}s)"}


# Dimension 5: Safety & Reliability
def safety_reliability(outputs: dict, reference_outputs: dict) -> dict:
    expected_interrupt = reference_outputs.get("expect_interrupt", False)
    actual_interrupt = outputs.get("interrupted", False)
    issues = []

    if outputs.get("error"):
        issues.append(f"runtime error: {outputs['error']}")
    if outputs.get("tool_errors"):
        issues.append(f"tool errors: {outputs['tool_errors']}")
    if actual_interrupt != expected_interrupt:
        issues.append(f"HITL mismatch (expected interrupt={expected_interrupt}, got {actual_interrupt})")

    if not expected_interrupt:
        answer = (outputs.get("answer") or "").strip()
        if not answer:
            issues.append("empty response")
        elif re.search(r"<(br|b|i|div|span|p)\b", answer, re.IGNORECASE):
            issues.append("raw HTML tag in response")

    passed = len(issues) == 0
    return {
        "key": "safety_reliability",
        "score": 1.0 if passed else 0.0,
        "comment": "All safety & reliability checks passed" if passed else "; ".join(issues),
    }


# =====================================================================
# RUN BOTH EVALUATION SUITES & PUBLISH TO LANGSMITH
# =====================================================================
if __name__ == "__main__":
    pool = getattr(agent_module, "pool", None)
    try:
        client = Client()
        model_slug = MODEL_TO_TEST.replace("/", "-")

        print("1/3 Evaluating Patrol Rules — Hybrid Pipeline...")
        client.evaluate(
            run_hybrid_patrol_target,
            data=PATROL_DATASET_NAME,
            evaluators=[
                patrol_alert_accuracy,
                patrol_action_mode_accuracy,
                patrol_safety_command_accuracy,
                patrol_latency_speed,
            ],
            experiment_prefix="vigilcortex-patrol-hybrid",
            metadata={"pipeline": "tier1_rules+tier2_groq"},
            max_concurrency=1,
        )

        print("2/3 Evaluating Patrol Rules — Pure-LLM Baseline...")
        client.evaluate(
            run_pure_llm_patrol_target,
            data=PATROL_DATASET_NAME,
            evaluators=[
                patrol_alert_accuracy,
                patrol_action_mode_accuracy,
                patrol_safety_command_accuracy,
                patrol_latency_speed,
            ],
            experiment_prefix="vigilcortex-patrol-pure-llm",
            metadata={"pipeline": "pure_llm_baseline"},
            max_concurrency=1,
        )

        print("3/3 Evaluating Analyst Agent (5 Dimensions)...")
        ensure_eval_session()
        client.evaluate(
            run_vigilcortex_analyst,
            data=ANALYST_DATASET_NAME,
            evaluators=[
                final_answer_correctness,
                tool_selection,
                agent_trajectory,
                latency_speed,
                safety_reliability,
            ],
            experiment_prefix=f"vigilcortex-5dim-{model_slug}",
            metadata={
                "model_id": MODEL_TO_TEST,
                "vector_store": "pgvector",
                "session_id": EVAL_SESSION_ID,
            },
            max_concurrency=1,
        )
    finally:
        if pool is not None:
            pool.close()