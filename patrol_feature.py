import os
import json
import uuid
import certifi
from collections import Counter
from typing import Generator, List, Optional
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from schemas import Alert, FrameInput, FrameLog
from alert_rules import (
    evaluate_rules,
    STANDARD_ALTITUDE_M,
    DEFAULT_ORIGIN_ZONE,
)
from indexer_feature import (
    create_session,
    save_session_summary,
    index_frame,
    save_alert,
)

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
load_dotenv()

patrol_llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.3,
    reasoning_effort="low",
    max_tokens=350,
)


def evaluate_contextual_alert(
    frame: FrameInput,
    object_counts: Counter,
    recent_history: List[str],
    origin_zone: str,
    seen_rules: dict,
) -> Optional[Alert]:
    if not frame.detected_objects:
        return None
    if seen_rules.get(("contextual", frame.telemetry.zone), 0) >= 1:
        return None

    history_text = "\n".join(recent_history[-4:]) if recent_history else "None"
    prompt = (
        "You are an autonomous drone security analyst. Evaluate if this frame indicates a contextual "
        "security anomaly NOT expected during normal authorized daytime activity.\n"
        f"Frame #{frame.frame_id} | Time: {frame.timestamp.isoformat()} | Zone: {frame.telemetry.zone}\n"
        f"Objects: {frame.detected_objects}\n"
        f"Description: {frame.description}\n"
        f"Cumulative objects this patrol: {dict(object_counts)}\n"
        f"Recent frames:\n{history_text}\n\n"
        'Respond strictly in JSON: {"is_anomaly": bool, "severity": "WARNING"|"HIGH"|"CRITICAL", '
        '"rule_name": "short_snake_case", "reason": "1 concise sentence", "recommended_action": "1 concise sentence"}'
    )

    try:
        resp = patrol_llm.invoke([
            SystemMessage(content="Output valid JSON only. No markdown fences."),
            HumanMessage(content=prompt),
        ])
        raw = resp.content.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        parsed = json.loads(raw)
        if not parsed.get("is_anomaly"):
            return None

        sev = str(parsed.get("severity", "WARNING")).upper()
        if sev not in ("CRITICAL", "HIGH", "WARNING", "LOW"):
            sev = "WARNING"

        seen_rules[("contextual", frame.telemetry.zone)] = 1
        return Alert(
            alert_id=f"alert-{uuid.uuid4().hex[:8]}",
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            severity=sev,
            rule_name=parsed.get("rule_name", "contextual_anomaly"),
            reason=parsed.get("reason", "Suspicious contextual activity observed."),
            recommended_action=parsed.get("recommended_action", "Inspect zone and verify credentials."),
            action_mode="ALERT_ONLY",
            origin_zone=origin_zone,
        )
    except Exception:
        return None


def generate_patrol_summary(frame_logs: List[FrameLog], all_alerts: List[Alert]) -> str:
    frames_text = "\n".join([
        f"Frame {f.frame_id} ({f.timestamp.strftime('%H:%M')} at {f.zone}): {f.description}"
        for f in frame_logs
    ])
    alerts_text = "\n".join([
        f"[{a.severity} | {a.action_mode}] {a.rule_name}: {a.reason} (cmd={a.system_command or 'none'}, acknowledged={a.acknowledged})"
        for a in all_alerts
    ]) or "No alerts triggered."

    try:
        resp = patrol_llm.invoke([
            SystemMessage(
                content=(
                    "Write ONE operational sentence summarizing the drone patrol. "
                    "State what was scanned across zones. Mention altitude overrides, HITL prompts, "
                    "or emergency dockings ONLY if they are explicitly present in the alerts list below."
                )
            ),
            HumanMessage(content=f"Frames:\n{frames_text}\n\nAlerts:\n{alerts_text}"),
        ])
        return resp.content.strip().replace("\n", " ")
    except Exception:
        return f"Patrol completed across {len(frame_logs)} waypoints; {len(all_alerts)} alerts recorded."


def run_patrol(
    frames: List[FrameInput],
    scenario_name: str = "custom_patrol",
    session_id: Optional[str] = None,
) -> Generator[dict, None, None]:
    sid = session_id or f"patrol-{uuid.uuid4().hex[:8]}"
    create_session(sid, scenario_name)

    origin_zone = frames[0].telemetry.zone if frames else DEFAULT_ORIGIN_ZONE
    session_state = {
        "origin_zone": origin_zone,
        "battery_hitl_prompted": False,
        "battery_override_until_5pct": False,
        "emergency_land_triggered": False,
        "seen_rules": {},
        "object_counts": {},
    }

    yield {
        "type": "session_start",
        "session_id": sid,
        "scenario": scenario_name,
        "origin_zone": origin_zone,
    }

    object_counts: Counter = Counter()
    recent_history: List[str] = []
    frame_logs: List[FrameLog] = []
    all_alerts: List[Alert] = []

    for frame in frames:
        for obj in frame.detected_objects:
            object_counts[obj.lower()] += 1
        session_state["object_counts"] = dict(object_counts)

        # 1. Index raw telemetry and description in NeonDB + PGVector
        index_frame(sid, frame)

        # 2. Tier 1 Rules
        triggered_alerts = evaluate_rules(frame, session_state)

        # 3. Tier 2 Contextual Reasoning (only if no Tier 1 security rule triggered)
        has_security_alert = any(a.action_mode == "ALERT_ONLY" for a in triggered_alerts)
        if not has_security_alert:
            ctx_alert = evaluate_contextual_alert(
                frame,
                object_counts,
                recent_history,
                origin_zone,
                session_state["seen_rules"],
            )
            if ctx_alert:
                triggered_alerts.append(ctx_alert)

        # 4. Execute Autonomous Urgent Commands immediately (NO HITL required)
        effective_telemetry = frame.telemetry.model_dump()
        executed_commands: List[str] = []
        emergency_docked = False

        for alert in triggered_alerts:
            if alert.action_mode == "AUTO_COMMAND":
                if alert.system_command == "SET_ALTITUDE_120M":
                    effective_telemetry["raw_altitude_m"] = frame.telemetry.altitude_m
                    effective_telemetry["altitude_m"] = STANDARD_ALTITUDE_M
                    executed_commands.append("SET_ALTITUDE_120M")
                    # Autonomous safety override: auto-resolved immediately
                    alert.acknowledged = True

                elif alert.system_command == "EMERGENCY_LAND_ORIGIN":
                    effective_telemetry["zone"] = origin_zone
                    effective_telemetry["altitude_m"] = 0.0
                    executed_commands.append("EMERGENCY_LAND_ORIGIN")
                    alert.acknowledged = True
                    emergency_docked = True

            save_alert(sid, alert)
            all_alerts.append(alert)

        effective_telemetry["origin_zone"] = origin_zone
        effective_telemetry["executed_commands"] = executed_commands

        log = FrameLog(
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            zone=effective_telemetry["zone"],
            description=frame.description,
            detected_objects=frame.detected_objects,
            alert=triggered_alerts[0] if triggered_alerts else None,
            alerts=triggered_alerts,
        )
        frame_logs.append(log)
        recent_history.append(
            f"Frame {frame.frame_id} ({frame.timestamp.strftime('%H:%M')} at {frame.telemetry.zone}): {frame.description}"
        )

        yield {
            "type": "frame_processed",
            "session_id": sid,
            "origin_zone": origin_zone,
            "telemetry": effective_telemetry,
            "object_counts": dict(object_counts),
            "log": log.model_dump(mode="json"),
        }

        # In real life, once a drone makes an emergency landing at the dock, the patrol stops immediately
        if emergency_docked:
            break

    summary = generate_patrol_summary(frame_logs, all_alerts)
    save_session_summary(sid, summary)

    yield {
        "type": "patrol_complete",
        "session_id": sid,
        "origin_zone": origin_zone,
        "summary": summary,
        "total_frames": len(frame_logs),
        "total_alerts": len(all_alerts),
    }