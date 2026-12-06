import uuid
from typing import Optional
from schemas import Alert, FrameInput

#*****************************************************************************************************************************
# Security & Safety Thresholds
SENSITIVE_ZONES = {"main_gate", "north_perimeter", "south_perimeter"}
PERSON_LABELS = {"person", "pedestrian"}

#*****************************************************************************************************************************
# Deterministic Rule Engine
def evaluate_rules(frame: FrameInput) -> Optional[Alert]:
    objects = {obj.lower() for obj in frame.detected_objects}
    zone = frame.telemetry.zone.lower()
    hour = frame.timestamp.hour

    # Rule 1: Drone Flight Safety
    if frame.telemetry.altitude_m < 5.0 or frame.telemetry.battery_pct <= 15:
        return Alert(
            alert_id=f"alert-{uuid.uuid4().hex[:8]}",
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            severity="CRITICAL",
            rule_name="drone_safety_anomaly",
            reason=f"Unsafe telemetry in {zone}: altitude={frame.telemetry.altitude_m}m, battery={frame.telemetry.battery_pct}%.",
            recommended_action="Abort patrol immediately and initiate Return-to-Dock (RTD).",
        )

    # Rule 2: Midnight Perimeter Intrusion (00:00 - 05:00)
    if 0 <= hour < 5 and (objects & PERSON_LABELS) and zone in SENSITIVE_ZONES:
        return Alert(
            alert_id=f"alert-{uuid.uuid4().hex[:8]}",
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            severity="CRITICAL",
            rule_name="midnight_perimeter_intrusion",
            reason=f"Person detected at {zone} during restricted night hours ({frame.timestamp.strftime('%H:%M')}).",
            recommended_action="Lock camera onto subject, activate deterrent, and notify security.",
        )

    # Rule 3: Restricted Zone Activity
    if zone == "restricted_warehouse" and len(objects) > 0:
        return Alert(
            alert_id=f"alert-{uuid.uuid4().hex[:8]}",
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            severity="WARNING",
            rule_name="restricted_zone_activity",
            reason=f"Detected {', '.join(objects)} inside restricted_warehouse.",
            recommended_action="Verify personnel authorization and log entry.",
        )

    return None