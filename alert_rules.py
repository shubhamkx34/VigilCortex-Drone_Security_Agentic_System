import uuid
from typing import Callable, List, Optional
from schemas import Alert, FrameInput

#*****************************************************************************************************************************
# Configurable Flight & Safety Thresholds
STANDARD_ALTITUDE_M = 120.0
MIN_SAFE_ALTITUDE_M = 10.0
BATTERY_HITL_PCT = 20
BATTERY_CRITICAL_PCT = 5
DEFAULT_ORIGIN_ZONE = "main_gate"

TAMPERING_KEYWORDS = (
    "forcing", "force", "bolt cutter", "crowbar", "prying", "pry",
    "climbing", "scaling", "cut through", "tampering", "breach",
)
AUTHORIZED_KEYWORDS = ("authorized", "scheduled", "valid", "verified", "permit", "designated")
UNATTENDED_OBJECTS = ("backpack", "bag", "package", "crate", "box", "case")
VEHICLE_OBJECTS = ("truck", "van", "car")


def _make_alert_id() -> str:
    return f"alert-{uuid.uuid4().hex[:8]}"


def _is_authorized_context(description: str) -> bool:
    low = description.lower()
    return any(word in low for word in AUTHORIZED_KEYWORDS)


#*****************************************************************************************************************************
# Rule 1: Critical Low Altitude -> Autonomous Climb to 120m Standard (NO HITL)
def rule_critical_altitude(frame: FrameInput, state: dict) -> Optional[Alert]:
    alt = frame.telemetry.altitude_m
    if alt < MIN_SAFE_ALTITUDE_M:
        return Alert(
            alert_id=_make_alert_id(),
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            severity="CRITICAL",
            rule_name="drone_altitude_override",
            reason=(
                f"Unsafe altitude drop ({alt}m) in {frame.telemetry.zone} "
                f"(below {int(MIN_SAFE_ALTITUDE_M)}m safety floor): {frame.description}"
            ),
            recommended_action=(
                f"Auto-command executed: climb immediately to regain and maintain the "
                f"{int(STANDARD_ALTITUDE_M)}m flying standard."
            ),
            action_mode="AUTO_COMMAND",
            system_command="SET_ALTITUDE_120M",
            origin_zone=state.get("origin_zone", DEFAULT_ORIGIN_ZONE),
        )
    return None


#*****************************************************************************************************************************
# Rule 2: Critical Battery (<= 5%) -> Autonomous Emergency Landing at Source Point (NO HITL)
def rule_battery_critical(frame: FrameInput, state: dict) -> Optional[Alert]:
    bat = frame.telemetry.battery_pct
    origin = state.get("origin_zone", DEFAULT_ORIGIN_ZONE)
    if bat <= BATTERY_CRITICAL_PCT:
        if state.get("emergency_land_triggered"):
            return None
        state["emergency_land_triggered"] = True
        return Alert(
            alert_id=_make_alert_id(),
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            severity="CRITICAL",
            rule_name="battery_critical_auto_land",
            reason=f"Critical battery depletion ({bat}%) in {frame.telemetry.zone}. Emergency failsafe engaged.",
            recommended_action=(
                f"Auto-command executed: immediate emergency landing at takeoff source ({origin}). "
                f"No operator permission required."
            ),
            action_mode="AUTO_COMMAND",
            system_command="EMERGENCY_LAND_ORIGIN",
            origin_zone=origin,
        )
    return None


#*****************************************************************************************************************************
# Rule 3: Low Battery (6% to 20%) -> HITL Decision Prompt in Alerts Section
def rule_battery_low_hitl(frame: FrameInput, state: dict) -> Optional[Alert]:
    bat = frame.telemetry.battery_pct
    origin = state.get("origin_zone", DEFAULT_ORIGIN_ZONE)
    if BATTERY_CRITICAL_PCT < bat <= BATTERY_HITL_PCT:
        if state.get("battery_hitl_prompted") or state.get("battery_override_until_5pct"):
            return None
        state["battery_hitl_prompted"] = True
        return Alert(
            alert_id=_make_alert_id(),
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            severity="WARNING",
            rule_name="battery_low_hitl_decision",
            reason=(
                f"Drone battery reached {bat}% over {frame.telemetry.zone}. "
                f"Select whether to land at the source point ({origin}) for charging or patrol until 5%."
            ),
            recommended_action="Operator HITL choice required: land at source dock or continue patrolling until 5%.",
            action_mode="HITL_REQUIRED",
            origin_zone=origin,
            hitl_options=[
                {
                    "id": "land_origin_charge",
                    "label": f"Land at source ({origin.replace('_', ' ')}) to charge",
                },
                {
                    "id": "patrol_until_5pct",
                    "label": "Keep patrolling until 5% battery",
                },
            ],
        )
    return None


#*****************************************************************************************************************************
# Rule 4: Active Perimeter Tampering / Forced Entry (Dynamic Action per Threat)
def rule_perimeter_tampering(frame: FrameInput, state: dict) -> Optional[Alert]:
    low = frame.description.lower()
    matched = [kw for kw in TAMPERING_KEYWORDS if kw in low]
    if not matched:
        return None

    seen = state.setdefault("seen_rules", {})
    key = ("perimeter_tampering", frame.telemetry.zone)
    if seen.get(key, 0) >= 1:
        return None
    seen[key] = 1

    action_detail = (
        f"Lock optical zoom on {frame.telemetry.zone}, trigger strobe/audio deterrent, "
        f"and dispatch response team to intercept forced entry."
    )
    return Alert(
        alert_id=_make_alert_id(),
        frame_id=frame.frame_id,
        timestamp=frame.timestamp,
        severity="CRITICAL",
        rule_name="perimeter_tampering_detected",
        reason=f"Active breach behavior ({matched[0]}) in {frame.telemetry.zone}: {frame.description}",
        recommended_action=action_detail,
        action_mode="ALERT_ONLY",
        origin_zone=state.get("origin_zone", DEFAULT_ORIGIN_ZONE),
    )


#*****************************************************************************************************************************
# Rule 5: Midnight Perimeter Intrusion (Deduplicated & Escalated on Repeat)
def rule_midnight_intrusion(frame: FrameInput, state: dict) -> Optional[Alert]:
    hour = frame.timestamp.hour
    objects = [o.lower() for o in frame.detected_objects]
    if not (0 <= hour < 5 and "person" in objects):
        return None

    # Skip if active tampering rule already fired on this exact frame
    if any(kw in frame.description.lower() for kw in TAMPERING_KEYWORDS):
        return None

    seen = state.setdefault("seen_rules", {})
    key = ("midnight_intrusion", frame.telemetry.zone)
    count = seen.get(key, 0) + 1
    seen[key] = count

    if count == 1:
        return Alert(
            alert_id=_make_alert_id(),
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            severity="HIGH",
            rule_name="midnight_perimeter_intrusion",
            reason=f"Nighttime human presence at {frame.telemetry.zone} ({frame.timestamp.strftime('%H:%M')} UTC): {frame.description}",
            recommended_action=f"Maintain spotlight tracking over {frame.telemetry.zone} and alert night security desk.",
            action_mode="ALERT_ONLY",
            origin_zone=state.get("origin_zone", DEFAULT_ORIGIN_ZONE),
        )
    if count == 2:
        return Alert(
            alert_id=_make_alert_id(),
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            severity="CRITICAL",
            rule_name="midnight_intrusion_escalated",
            reason=f"Persistent subject remains in {frame.telemetry.zone} across multiple frames: {frame.description}",
            recommended_action=f"Escalate to immediate guard dispatch at {frame.telemetry.zone} and record continuous video.",
            action_mode="ALERT_ONLY",
            origin_zone=state.get("origin_zone", DEFAULT_ORIGIN_ZONE),
        )
    # Suppress redundant 3rd+ identical alert in the same zone
    return None


#*****************************************************************************************************************************
# Rule 6: Restricted Warehouse Unauthorized Access (Deduplicated)
def rule_restricted_warehouse(frame: FrameInput, state: dict) -> Optional[Alert]:
    if frame.telemetry.zone != "restricted_warehouse":
        return None
    if _is_authorized_context(frame.description):
        return None

    objects = [o.lower() for o in frame.detected_objects]
    flagged = [o for o in objects if o in ("person", "truck", "car", "van")]
    if not flagged:
        return None

    seen = state.setdefault("seen_rules", {})
    key = ("restricted_zone_breach", tuple(sorted(set(flagged))))
    if seen.get(key, 0) >= 1:
        return None
    seen[key] = 1

    return Alert(
        alert_id=_make_alert_id(),
        frame_id=frame.frame_id,
        timestamp=frame.timestamp,
        severity="HIGH",
        rule_name="restricted_zone_breach",
        reason=f"Unauthorized {', '.join(flagged)} inside restricted_warehouse: {frame.description}",
        recommended_action="Seal warehouse loading shutters, verify access logs, and send security to restricted_warehouse.",
        action_mode="ALERT_ONLY",
        origin_zone=state.get("origin_zone", DEFAULT_ORIGIN_ZONE),
    )


#*****************************************************************************************************************************
# Rule 7: Unattended / Abandoned Object Detection
def rule_abandoned_object(frame: FrameInput, state: dict) -> Optional[Alert]:
    objects = [o.lower() for o in frame.detected_objects]
    matched_objs = [o for o in objects if o in UNATTENDED_OBJECTS]
    if not matched_objs:
        return None

    seen = state.setdefault("seen_rules", {})
    key = ("abandoned_object", frame.telemetry.zone)
    if seen.get(key, 0) >= 1:
        return None
    seen[key] = 1

    return Alert(
        alert_id=_make_alert_id(),
        frame_id=frame.frame_id,
        timestamp=frame.timestamp,
        severity="WARNING",
        rule_name="unattended_object_alert",
        reason=f"Unattended {matched_objs[0]} spotted in {frame.telemetry.zone}: {frame.description}",
        recommended_action=f"Keep safe clearance, capture high-res photo, and notify on-site security to inspect {frame.telemetry.zone}.",
        action_mode="ALERT_ONLY",
        origin_zone=state.get("origin_zone", DEFAULT_ORIGIN_ZONE),
    )


#*****************************************************************************************************************************
# Rule 8: Repeat Unverified Vehicle Surveillance (Cross-Frame Memory)
def rule_repeat_vehicle_surveillance(frame: FrameInput, state: dict) -> Optional[Alert]:
    if _is_authorized_context(frame.description):
        return None

    counts = state.get("object_counts", {})
    objects = [o.lower() for o in frame.detected_objects]
    seen = state.setdefault("seen_rules", {})

    for v_type in VEHICLE_OBJECTS:
        if v_type in objects and counts.get(v_type, 0) >= 2:
            key = ("repeat_vehicle", v_type)
            if seen.get(key, 0) >= 1:
                continue
            seen[key] = 1
            return Alert(
                alert_id=_make_alert_id(),
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                severity="WARNING",
                rule_name="repeat_vehicle_activity",
                reason=(
                    f"Unverified {v_type} logged {counts[v_type]} times during patrol "
                    f"(latest in {frame.telemetry.zone}): {frame.description}"
                ),
                recommended_action=f"Capture license plate in {frame.telemetry.zone} and verify against approved delivery roster.",
                action_mode="ALERT_ONLY",
                origin_zone=state.get("origin_zone", DEFAULT_ORIGIN_ZONE),
            )
    return None


#*****************************************************************************************************************************
# Extensible Rule Registry
RULE_REGISTRY: List[Callable[[FrameInput, dict], Optional[Alert]]] = [
    rule_critical_altitude,
    rule_battery_critical,
    rule_battery_low_hitl,
    rule_perimeter_tampering,
    rule_midnight_intrusion,
    rule_restricted_warehouse,
    rule_abandoned_object,
    rule_repeat_vehicle_surveillance,
]


def evaluate_rules(frame: FrameInput, session_state: Optional[dict] = None) -> List[Alert]:
    state = session_state if session_state is not None else {}
    triggered: List[Alert] = []
    for rule_fn in RULE_REGISTRY:
        alert = rule_fn(frame, state)
        if alert:
            triggered.append(alert)
    return triggered


def evaluate_hard_rules(frame: FrameInput) -> Optional[Alert]:
    alerts = evaluate_rules(frame, {})
    return alerts[0] if alerts else None