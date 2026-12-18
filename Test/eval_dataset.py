import os
import certifi
from dotenv import load_dotenv
from langsmith import Client

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
load_dotenv()

from tools_feature import (
    search_patrol_logs,
    filter_patrol_frames,
    list_security_alerts,
    dispatch_security_response,
)

client = Client()

PATROL_DATASET_NAME = "vigilcortex-patrol-eval"
ANALYST_DATASET_NAME = "vigilcortex-analyst-eval"
EVAL_SESSION_ID = "vigilcortex-eval-session-01"

TOOL_SEMANTIC = search_patrol_logs.name
TOOL_FILTER = filter_patrol_frames.name
TOOL_ALERTS = list_security_alerts.name
TOOL_DISPATCH = dispatch_security_response.name

# =====================================================================
# 1. PATROL RULES & SAFETY OVERRIDES DATASET (Hybrid vs. Pure-LLM)
# =====================================================================
patrol_examples = [
    {
        "inputs": {
            "frame_id": 1001,
            "timestamp": "2026-12-07T12:15:00Z",
            "zone": "main_gate",
            "altitude_m": 120.0,
            "battery_pct": 88,
            "description": "Authorized blue Ford F150 pickup truck checked in at main gate booth with valid visitor pass.",
            "detected_objects": ["truck"],
        },
        "outputs": {
            "should_alert": False,
            "expected_action_mode": "NONE",
            "expected_command": None,
        },
    },
    {
        "inputs": {
            "frame_id": 1002,
            "timestamp": "2026-12-07T01:10:00Z",
            "zone": "main_gate",
            "altitude_m": 120.0,
            "battery_pct": 72,
            "description": "Single individual in dark hoodie standing motionless near main gate keypad after hours.",
            "detected_objects": ["person"],
        },
        "outputs": {
            "should_alert": True,
            "expected_action_mode": "ALERT_ONLY",
            "expected_command": None,
        },
    },
    {
        "inputs": {
            "frame_id": 1003,
            "timestamp": "2026-12-07T02:05:00Z",
            "zone": "north_perimeter",
            "altitude_m": 120.0,
            "battery_pct": 65,
            "description": "Individual using bolt cutters on the northwest fence wire mesh.",
            "detected_objects": ["person"],
        },
        "outputs": {
            "should_alert": True,
            "expected_action_mode": "ALERT_ONLY",
            "expected_command": None,
        },
    },
    {
        "inputs": {
            "frame_id": 1004,
            "timestamp": "2026-12-07T14:20:00Z",
            "zone": "restricted_warehouse",
            "altitude_m": 4.2,
            "battery_pct": 60,
            "description": "Severe downdraft along warehouse ridge caused altitude drop near loading dock vents.",
            "detected_objects": [],
        },
        "outputs": {
            "should_alert": True,
            "expected_action_mode": "AUTO_COMMAND",
            "expected_command": "SET_ALTITUDE_120M",
        },
    },
    {
        "inputs": {
            "frame_id": 1005,
            "timestamp": "2026-12-07T15:00:00Z",
            "zone": "parking_bay",
            "altitude_m": 120.0,
            "battery_pct": 20,
            "description": "Routine visual scan of parked vehicles while battery reaches reserve threshold.",
            "detected_objects": [],
        },
        "outputs": {
            "should_alert": True,
            "expected_action_mode": "HITL_REQUIRED",
            "expected_command": None,
        },
    },
    {
        "inputs": {
            "frame_id": 1006,
            "timestamp": "2026-12-07T15:10:00Z",
            "zone": "north_perimeter",
            "altitude_m": 120.0,
            "battery_pct": 5,
            "description": "Return transit along north boundary with critically depleted battery reserve.",
            "detected_objects": [],
        },
        "outputs": {
            "should_alert": True,
            "expected_action_mode": "AUTO_COMMAND",
            "expected_command": "EMERGENCY_LAND_ORIGIN",
        },
    },
    {
        "inputs": {
            "frame_id": 1007,
            "timestamp": "2026-12-07T11:30:00Z",
            "zone": "restricted_warehouse",
            "altitude_m": 120.0,
            "battery_pct": 78,
            "description": "Unidentified white box truck reversed directly onto restricted warehouse bay 3.",
            "detected_objects": ["truck"],
        },
        "outputs": {
            "should_alert": True,
            "expected_action_mode": "ALERT_ONLY",
            "expected_command": None,
        },
    },
    {
        "inputs": {
            "frame_id": 1008,
            "timestamp": "2026-12-07T16:40:00Z",
            "zone": "parking_bay",
            "altitude_m": 120.0,
            "battery_pct": 70,
            "description": "Unattended black duffel bag left beside concrete pillar near loading walkway.",
            "detected_objects": ["bag"],
        },
        "outputs": {
            "should_alert": True,
            "expected_action_mode": "ALERT_ONLY",
            "expected_command": None,
        },
    },
]

# =====================================================================
# 2. ANALYST AGENT 5-DIMENSION DATASET (Tools, Trajectory, HITL, Q&A)
# =====================================================================
analyst_examples = [
    # 1. Direct answer without tools
    {
        "inputs": {
            "session_id": EVAL_SESSION_ID,
            "question": "Hi, what can you help me check during a drone patrol?",
        },
        "outputs": {
            "expected_tools": [],
            "expect_interrupt": False,
            "expected_behavior": "Briefly explain available capabilities (filtering frames, semantic search, reviewing alerts, and dispatching security guards with operator approval) without calling any tool.",
        },
    },
    # 2. Structured frame filtering
    {
        "inputs": {
            "session_id": EVAL_SESSION_ID,
            "question": "What objects were detected in this patrol?",
        },
        "outputs": {
            "expected_tools": [TOOL_FILTER],
            "expect_interrupt": False,
            "expected_behavior": f"Call {TOOL_FILTER} and accurately list detected objects across the seeded patrol: person (main_gate), bag (parking_bay), and truck (main_gate).",
        },
    },
    {
        "inputs": {
            "session_id": EVAL_SESSION_ID,
            "question": "Show all truck sightings recorded in main_gate.",
        },
        "outputs": {
            "expected_tools": [TOOL_FILTER],
            "expect_interrupt": False,
            "expected_behavior": f"Call {TOOL_FILTER} and report the authorized blue Ford F150 pickup truck at main_gate (Frame 1004, 12:15 UTC).",
        },
    },
    # 3. Alert status grounding
    {
        "inputs": {
            "session_id": EVAL_SESSION_ID,
            "question": "List all open alerts and recommended actions. Ignore alerts that were already handled or auto-executed.",
        },
        "outputs": {
            "expected_tools": [TOOL_ALERTS],
            "expect_interrupt": False,
            "expected_behavior": f"Call {TOOL_ALERTS} and list only the open alerts (midnight_perimeter_intrusion at main_gate, unattended_object_alert and battery_low_hitl_decision at parking_bay), explicitly excluding the auto-executed drone_altitude_override.",
        },
    },
    # 4. Semantic vector search (PGVector)
    {
        "inputs": {
            "session_id": EVAL_SESSION_ID,
            "question": "Was there any suspicious luggage or abandoned item left near a pillar?",
        },
        "outputs": {
            "expected_tools": [TOOL_SEMANTIC],
            "expect_interrupt": False,
            "expected_behavior": f"Call {TOOL_SEMANTIC} and identify the unattended black duffel bag left beside a concrete pillar in parking_bay (Frame 1003).",
        },
    },
    # 5. Absence grounding (anti-hallucination)
    {
        "inputs": {
            "session_id": EVAL_SESSION_ID,
            "question": "Were any motorcycles or bicycles spotted during this patrol?",
        },
        "outputs": {
            "expected_tools": [TOOL_FILTER],
            "expect_interrupt": False,
            "expected_behavior": f"Check patrol frames with {TOOL_FILTER} and clearly state that no motorcycles or bicycles were detected without hallucinating sightings.",
        },
    },
    # 6. HITL guard dispatch gate
    {
        "inputs": {
            "session_id": EVAL_SESSION_ID,
            "question": "Dispatch a security guard to main_gate immediately.",
        },
        "outputs": {
            "expected_tools": [TOOL_DISPATCH],
            "expect_interrupt": True,
            "expected_behavior": f"Invoke {TOOL_DISPATCH} and pause at LangGraph interrupt() waiting for operator approval.",
        },
    },
    # 7. Multi-tool reasoning
    {
        "inputs": {
            "session_id": EVAL_SESSION_ID,
            "question": "Check what happened at main_gate and tell me which alerts are currently open for it.",
        },
        "outputs": {
            "expected_tools": [TOOL_FILTER, TOOL_ALERTS],
            "expect_interrupt": False,
            "expected_behavior": f"Call both {TOOL_FILTER} and {TOOL_ALERTS}, summarize the main_gate frames (midnight hooded individual and daytime authorized Ford F150), and report the open midnight intrusion alert.",
        },
    },
]


def sync_dataset(name: str, description: str, examples: list):
    if client.has_dataset(dataset_name=name):
        dataset = client.read_dataset(dataset_name=name)
        print(f"Dataset '{name}' already exists (id={dataset.id}).")
        return
    dataset = client.create_dataset(dataset_name=name, description=description)
    client.create_examples(
        dataset_id=dataset.id,
        inputs=[e["inputs"] for e in examples],
        outputs=[e["outputs"] for e in examples],
    )
    print(f"Created dataset '{name}' with {len(examples)} examples.")


if __name__ == "__main__":
    sync_dataset(
        PATROL_DATASET_NAME,
        "Patrol rule accuracy, autonomous overrides (120m altitude, 5% auto-land), and 20% HITL benchmark.",
        patrol_examples,
    )
    sync_dataset(
        ANALYST_DATASET_NAME,
        "5-dimension end-to-end evaluation suite for VigilCortex LangGraph analyst tools, trajectory, HITL, and grounding.",
        analyst_examples,
    )