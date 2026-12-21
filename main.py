import os
import json
import time
import uuid
import certifi
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv

from datetime import datetime, timedelta, timezone
from typing import List, Optional
import uvicorn
from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from fastapi.templating import Jinja2Templates
from langchain_core.messages import HumanMessage, AIMessage, AIMessageChunk, ToolMessage
from langgraph.types import Command

from schemas import FrameInput, Telemetry
from scenario_engine import get_scenario_meta, build_dynamic_patrol
from indexer_feature import (
    init_db,
    reset_db,
    search_frames_filter,
    search_frames_semantic,
    get_alerts,
    acknowledge_alert,
    resolve_alert_hitl,
    get_sessions_history,
    get_session_details,
)
from patrol_feature import run_patrol
from vision_feature import analyze_image_bytes
from agent import chatbot, ALLOWED_MODELS, DEFAULT_MODEL

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
load_dotenv()

#*****************************************************************************************************************************
# App & Directory Setup
app = FastAPI(title="VigilCortex — Autonomous Drone Security Analyst")

Path("templates").mkdir(exist_ok=True)
templates = Jinja2Templates(directory="templates")

init_db()


def sse_data(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"


#*****************************************************************************************************************************

LOGO_PATH = Path(__file__).resolve().parent / "templates" / "logo.png"

@app.get("/logo.png", include_in_schema=False)
@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return FileResponse(LOGO_PATH, media_type="image/png")

# Frontend & Health Routes
@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={})


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/api/meta")
async def get_meta():
    return {
        "scenarios": get_scenario_meta(),
        "models": ALLOWED_MODELS,
        "default_model": DEFAULT_MODEL,
    }


@app.post("/api/reset")
async def reset_all():
    reset_db()
    return {"success": True}


#*****************************************************************************************************************************
# Patrol History & Audit Routes
@app.get("/api/sessions")
async def list_sessions():
    return {"sessions": get_sessions_history()}


@app.get("/api/sessions/{session_id}")
async def load_session(session_id: str):
    details = get_session_details(session_id)
    if not details["session"]:
        return JSONResponse({"error": "Session not found"}, status_code=404)
    return details


#*****************************************************************************************************************************
# Live Patrol SSE Stream (Dynamic Scenario Generation per Run)
@app.post("/api/patrol/stream")
async def patrol_stream(request: Request):
    data = await request.json()
    scenario_name = data.get("scenario", "scenario_midnight_patrol")

    try:
        frames = build_dynamic_patrol(scenario_name)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)

    def event_generator():
        try:
            for event in run_patrol(frames, scenario_name=scenario_name):
                yield sse_data(event)
                ev_type = event.get("type")
                if ev_type == "session_start":
                    time.sleep(1.5)
                elif ev_type == "frame_processed":
                    alerts = event.get("log", {}).get("alerts", [])
                    has_hitl = any(a.get("action_mode") == "HITL_REQUIRED" for a in alerts)
                    time.sleep(6.5 if has_hitl else 3.5)
        except Exception as e:
            yield sse_data({"type": "error", "error": str(e)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


#*****************************************************************************************************************************
# Custom Frame Injection — Text-Simulated Mode
@app.post("/api/patrol/custom-text")
async def patrol_custom_text(request: Request):
    data = await request.json()

    timestamp_raw = data.get("timestamp")
    ts = datetime.fromisoformat(timestamp_raw.replace("Z", "+00:00")) if timestamp_raw else datetime.now(timezone.utc)

    raw_objects = data.get("detected_objects", [])
    if isinstance(raw_objects, str):
        raw_objects = [o.strip().lower() for o in raw_objects.split(",") if o.strip()]

    frame = FrameInput(
        frame_id=int(data.get("frame_id", 900 + int(time.time()) % 100)),
        timestamp=ts,
        telemetry=Telemetry(
            zone=data.get("zone", "main_gate"),
            altitude_m=float(data.get("altitude_m", 120.0)),
            lat=float(data.get("lat", 28.6139)),
            lon=float(data.get("lon", 77.2090)),
            battery_pct=int(data.get("battery_pct", 85)),
        ),
        description=data.get("description", "").strip(),
        detected_objects=raw_objects,
    )

    session_id = data.get("session_id") or None
    events = list(run_patrol([frame], scenario_name="custom_text_injection", session_id=session_id))
    return {"events": events}


#*****************************************************************************************************************************
# Custom Frame Injection — Real Image Mode (Gemini Vision)
@app.post("/api/patrol/custom-image")
async def patrol_custom_image(
    files: List[UploadFile] = File(...),
    zone: str = Form("main_gate"),
    altitude_m: float = Form(120.0),
    battery_pct: int = Form(85),
    timestamp: Optional[str] = Form(None),
    session_id: Optional[str] = Form(None),
):
    sorted_files = sorted(files, key=lambda f: f.filename or "")
    base_ts = (
        datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if timestamp
        else datetime.now(timezone.utc)
    )
    base_frame_id = int(time.time()) % 9000 + 100

    frames: List[FrameInput] = []
    vision_results = []

    for idx, upload in enumerate(sorted_files):
        image_bytes = await upload.read()
        mime_type = upload.content_type or "image/jpeg"
        vision_out = analyze_image_bytes(image_bytes, mime_type=mime_type)
        vision_results.append({
            "filename": upload.filename,
            **vision_out.model_dump(),
        })

        frames.append(
            FrameInput(
                frame_id=base_frame_id + idx,
                timestamp=base_ts + timedelta(seconds=idx * 30),
                telemetry=Telemetry(
                    zone=zone,
                    altitude_m=altitude_m,
                    lat=28.6139,
                    lon=77.2090,
                    battery_pct=max(1, battery_pct - idx * 2),
                ),
                description=vision_out.description,
                detected_objects=vision_out.detected_objects,
            )
        )

    scenario_label = "visdrone_video_sequence" if len(frames) > 1 else "custom_image_vision"
    events = list(run_patrol(frames, scenario_name=scenario_label, session_id=session_id or None))

    return {
        "count": len(frames),
        "vision": vision_results[0] if len(vision_results) == 1 else vision_results,
        "events": events,
    }

#*****************************************************************************************************************************
# Queryable Frame Index & Alerts Routes
@app.get("/api/frames")
async def query_frames(
    session_id: Optional[str] = None,
    object_type: Optional[str] = None,
    zone: Optional[str] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    q: Optional[str] = None,
):
    if q and q.strip():
        docs = search_frames_semantic(q.strip(), session_id=session_id or None, k=5)
        return {
            "mode": "semantic",
            "results": [
                {"content": d.page_content, "metadata": d.metadata}
                for d in docs
            ],
        }

    st = datetime.fromisoformat(start_time.replace("Z", "+00:00")) if start_time else None
    et = datetime.fromisoformat(end_time.replace("Z", "+00:00")) if end_time else None

    rows = search_frames_filter(
        session_id=session_id or None,
        object_type=object_type or None,
        zone=zone or None,
        start_time=st,
        end_time=et,
    )
    return {"mode": "filter", "results": rows}


@app.get("/api/alerts")
async def fetch_alerts(session_id: Optional[str] = None):
    return {"alerts": get_alerts(session_id=session_id or None)}


@app.post("/api/alerts/{alert_id}/acknowledge")
async def ack_alert(alert_id: str):
    updated = acknowledge_alert(alert_id)
    return {"success": updated, "alert_id": alert_id}


@app.post("/api/alerts/{alert_id}/decision")
async def alert_hitl_decision(alert_id: str, request: Request):
    data = await request.json()
    decision = str(data.get("decision", "")).strip()

    command_map = {
        "land_origin_charge": "RETURN_TO_ORIGIN_CHARGE",
        "patrol_until_5pct": "CONTINUE_PATROL_UNTIL_5PCT",
    }
    system_command = command_map.get(decision, f"OPERATOR_CMD_{decision.upper()}")
    updated = resolve_alert_hitl(alert_id, decision, system_command)

    if not updated:
        return JSONResponse({"success": False, "error": "Alert not found"}, status_code=404)

    origin = updated.get("origin_zone") or "main_gate"
    if decision == "land_origin_charge":
        drone_action = {
            "stop_patrol": True,
            "zone": origin,
            "altitude_m": 0.0,
            "message": f"Patrol terminated by operator. Drone landed at source dock ({origin}) for charging.",
        }
    else:
        drone_action = {
            "stop_patrol": False,
            "message": "Continuing multi-zone patrol circuit. Failsafe auto-landing armed at 5% battery.",
        }

    return {
        "success": True,
        "alert": updated,
        "drone_action": drone_action,
    }

#*****************************************************************************************************************************
# Follow-Up Q&A & HITL Streaming Helper
def stream_graph_execution(payload, config, thread_id):
    try:
        for chunk, metadata in chatbot.stream(payload, config=config, stream_mode="messages"):
            if isinstance(chunk, ToolMessage):
                tool_name = getattr(chunk, "name", "tool")
                yield sse_data({"token": f"⚙️ *Using {tool_name}...*\n\n"})
                continue

            if getattr(chunk, "tool_calls", None) or (
                isinstance(chunk, AIMessageChunk) and chunk.additional_kwargs.get("tool_calls")
            ):
                continue

            if isinstance(chunk, (AIMessage, AIMessageChunk)) and chunk.content:
                if isinstance(chunk.content, list):
                    for part in chunk.content:
                        if isinstance(part, dict) and "text" in part:
                            yield sse_data({"token": part["text"]})
                        elif isinstance(part, str):
                            yield sse_data({"token": part})
                elif isinstance(chunk.content, str):
                    yield sse_data({"token": chunk.content})

        current_state = chatbot.get_state(config)
        if current_state.tasks and current_state.tasks[0].interrupts:
            prompt_text = current_state.tasks[0].interrupts[0].value
            yield sse_data({"interrupt": prompt_text, "thread_id": thread_id})
        else:
            yield sse_data({"done": True, "thread_id": thread_id})

    except Exception as e:
        yield sse_data({"error": str(e), "done": True})


#*****************************************************************************************************************************
# Follow-Up Q&A Chat & HITL Resume Endpoints
@app.post("/api/chat/stream")
async def chat_stream(request: Request):
    data = await request.json()
    user_message = data.get("message", "").strip()
    thread_id = data.get("thread_id") or str(uuid.uuid4())
    session_id = data.get("session_id", "")
    model_id = data.get("model", DEFAULT_MODEL)

    if not user_message:
        return JSONResponse({"error": "Message cannot be empty."}, status_code=400)

    config = {
        "configurable": {
            "thread_id": thread_id,
            "session_id": session_id,
            "model_id": model_id,
        },
        "metadata": {"thread_id": thread_id, "session_id": session_id},
        "run_name": "VigilCortex_QA",
    }
    payload = {"messages": [HumanMessage(content=user_message)]}

    return StreamingResponse(
        stream_graph_execution(payload, config, thread_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.post("/api/chat/resume")
async def chat_resume(request: Request):
    data = await request.json()
    decision = data.get("decision")
    thread_id = data.get("thread_id")
    session_id = data.get("session_id", "")
    model_id = data.get("model", DEFAULT_MODEL)

    config = {
        "configurable": {
            "thread_id": thread_id,
            "session_id": session_id,
            "model_id": model_id,
        },
        "metadata": {"thread_id": thread_id, "session_id": session_id},
        "run_name": "VigilCortex_HITL",
    }
    payload = Command(resume=decision)

    return StreamingResponse(
        stream_graph_execution(payload, config, thread_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)