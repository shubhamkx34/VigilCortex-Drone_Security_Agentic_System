from datetime import datetime
from typing import List, Literal, Optional
from pydantic import BaseModel, Field

class Telemetry(BaseModel):
    zone: str = Field(description="Property zone (e.g., main_gate, north_perimeter, parking_bay)")
    altitude_m: float = Field(ge=0.0, description="Altitude in meters")
    lat: float
    lon: float
    battery_pct: int = Field(ge=0, le=100)

class FrameInput(BaseModel):
    frame_id: int
    timestamp: datetime
    telemetry: Telemetry
    description: str
    detected_objects: List[str]

class Alert(BaseModel):
    alert_id: str
    frame_id: int
    timestamp: datetime
    severity: Literal["INFO", "WARNING", "CRITICAL"]
    rule_name: str
    reason: str
    recommended_action: str
    acknowledged: bool = False

class FrameLog(BaseModel):
    frame_id: int
    timestamp: datetime
    zone: str
    altitude_m: float
    detected_objects: List[str]
    description: str
    alert: Optional[Alert] = None