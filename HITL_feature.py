from langchain_core.tools import tool
from langgraph.types import interrupt
from indexer_feature import acknowledge_alert

#*****************************************************************************************************************************
# Human-in-the-Loop Security Escalation Tool
@tool
def dispatch_security_response(zone: str, action: str, alert_id: str = "") -> dict:
    """
    Dispatch a security guard, activate drone spotlight/siren, or trigger Return-to-Dock (RTD).
    HUMAN-IN-THE-LOOP: Pauses and waits for explicit operator approval ('yes' / 'no').
    """
    decision = interrupt(
        f"Approve security action '{action}' at zone '{zone}'? (yes/no)"
    )

    if isinstance(decision, str) and decision.lower() == "yes":
        if alert_id.strip():
            acknowledge_alert(alert_id.strip())
        return {
            "status": "approved",
            "message": f"Action '{action}' executed for zone '{zone}'.",
            "zone": zone,
            "action": action,
            "alert_id": alert_id,
        }

    return {
        "status": "cancelled",
        "message": f"Action '{action}' at zone '{zone}' was declined by operator.",
        "zone": zone,
        "action": action,
    }