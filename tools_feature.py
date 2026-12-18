from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
from indexer_feature import (
    search_frames_semantic,
    search_frames_filter,
    get_alerts,
)

#*****************************************************************************************************************************
def _get_session_id(config: RunnableConfig):
    sid = config.get("configurable", {}).get("session_id", "")
    return sid.strip() or None


#*****************************************************************************************************************************
# Tool 1: Semantic Search Over Indexed Drone Frames (PGVector)
@tool
def search_patrol_logs(query: str, config: RunnableConfig) -> str:
    """
    Search indexed drone video frames using semantic similarity.
    Use this for questions about patrol activities, timelines, or frame details.
    """
    docs = search_frames_semantic(query, session_id=_get_session_id(config), k=5)

    if not docs:
        return "No matching frames found for this patrol."

    return "\n".join([d.page_content for d in docs])


#*****************************************************************************************************************************
# Tool 2: Exact Filter by Object Type or Property Zone (PostgreSQL)
@tool
def filter_patrol_frames(config: RunnableConfig, object_type: str = "", zone: str = "") -> str:
    """
    Filter indexed frames strictly by object type (e.g., 'truck', 'person', 'car')
    and/or zone (e.g., 'main_gate', 'parking_bay', 'restricted_warehouse').
    """
    rows = search_frames_filter(
        session_id=_get_session_id(config),
        object_type=object_type.strip() or None,
        zone=zone.strip() or None,
    )

    if not rows:
        return "No frames matched the specified filter in this patrol."

    lines = []
    for r in rows:
        lines.append(
            f"Frame {r['frame_id']} | {r['timestamp']} | Zone: {r['zone']} | "
            f"Objects: {r['detected_objects']} | {r['description']}"
        )
    return "\n".join(lines)


#*****************************************************************************************************************************
# Tool 3: Fetch Triggered Security & Safety Alerts
@tool
def list_security_alerts(config: RunnableConfig) -> str:
    """
    Retrieve all triggered security and safety alerts for the current patrol,
    including severity, status (OPEN vs HANDLED), autonomous commands, and recommended actions.
    """
    alerts = get_alerts(session_id=_get_session_id(config))

    if not alerts:
        return "No alerts were triggered in this patrol."

    lines = []
    for a in alerts:
        mode = a.get("action_mode") or "ALERT_ONLY"
        cmd = a.get("system_command") or "none"
        if mode == "AUTO_COMMAND" and a["acknowledged"]:
            status = "AUTO-EXECUTED (HANDLED)"
        elif a["acknowledged"]:
            status = "HANDLED"
        else:
            status = "OPEN"

        lines.append(
            f"[{a['severity']} | {status}] Alert {a['alert_id']} (Frame {a['frame_id']} at {a['timestamp']}) | "
            f"Rule: {a['rule_name']} | Mode: {mode} | Command: {cmd} | "
            f"Reason: {a['reason']} | Action: {a['recommended_action']}"
        )
    return "\n".join(lines)


#*****************************************************************************************************************************
# Tool 4: Dispatch Security Guard (HITL Protected Action Gate)
@tool
def dispatch_security_response(zone: str, config: RunnableConfig) -> str:
    """
    Dispatch an on-site physical security guard or emergency response team to a specific zone.
    This action requires explicit Human-in-the-Loop (HITL) operator approval before execution.
    """
    decision = interrupt(f"Confirm dispatching a physical security guard team to {zone}?")
    if decision in ("yes", "approve", True):
        return f"Dispatch approved — security guard en route to {zone}."
    return f"Dispatch to {zone} declined by operator."