from datetime import datetime
from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class Telemetry(BaseModel):
    zone: str
    altitude_m: float
    lat: float
    lon: float
    battery_pct: int


class FrameInput(BaseModel):
    frame_id: int
    timestamp: datetime
    telemetry: Telemetry
    description: str
    detected_objects: List[str] = Field(default_factory=list)


class VisionOutput(BaseModel):
    description: str
    detected_objects: List[str] = Field(default_factory=list)


class Alert(BaseModel):
    alert_id: str
    frame_id: int
    timestamp: datetime
    severity: Literal["CRITICAL", "HIGH", "WARNING", "LOW"]
    rule_name: str
    reason: str
    recommended_action: str
    acknowledged: bool = False
    action_mode: Literal["ALERT_ONLY", "AUTO_COMMAND", "HITL_REQUIRED"] = "ALERT_ONLY"
    system_command: Optional[str] = None
    hitl_options: List[dict] = Field(default_factory=list)
    hitl_decision: Optional[str] = None
    origin_zone: Optional[str] = None


class FrameLog(BaseModel):
    frame_id: int
    timestamp: datetime
    zone: str
    description: str
    detected_objects: List[str] = Field(default_factory=list)
    alert: Optional[Alert] = None
    alerts: List[Alert] = Field(default_factory=list)