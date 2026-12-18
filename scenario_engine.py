import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List

from schemas import FrameInput, Telemetry

SCENARIOS_PATH = Path("data/scenarios.json")

ZONE_COORDS = {
    "main_gate": (28.6139, 77.2090),
    "parking_bay": (28.6144, 77.2095),
    "restricted_warehouse": (28.6149, 77.2102),
    "north_perimeter": (28.6155, 77.2092),
}

STANDARD_ALTITUDE_CHOICES = [119.5, 120.0, 120.5, 121.0]

# Standard waypoint circuit ensuring all 4 zones are covered
WAYPOINT_CIRCUIT = ["main_gate", "parking_bay", "restricted_warehouse", "north_perimeter", "main_gate"]


def load_raw_scenarios() -> dict:
    with open(SCENARIOS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_scenario_meta() -> List[dict]:
    raw = load_raw_scenarios()
    return [
        {"id": k, "label": v.get("label", k.replace("scenario_", "").replace("_", " ").title())}
        for k, v in raw.items()
    ]


def _build_battery_series(count: int, mode: str) -> List[int]:
    if count <= 0:
        return []

    if mode == "healthy":
        start = random.randint(88, 96)
        series = []
        for i in range(count):
            series.append(start - i * random.randint(2, 3))
        return series

    if mode == "moderate_drain":
        start = random.randint(68, 78)
        series = []
        for i in range(count):
            series.append(start - i * random.randint(3, 5))
        return series

    # Tactical drain: guaranteed to reach 20% mid-patrol, and drop to 5% at the final return leg
    if count < 4:
        return [32, 20, 5][:count]

    vals = []
    vals.append(random.randint(34, 40))
    hitl_idx = max(1, count - 2)

    for i in range(1, count):
        if i < hitl_idx:
            vals.append(max(22, vals[-1] - random.randint(5, 7)))
        elif i == hitl_idx:
            vals.append(20)  # triggers 20% HITL prompt
        elif i == count - 1:
            vals.append(random.choice([4, 5]))  # triggers 5% auto-land override if patrol continues
        else:
            vals.append(max(8, vals[-1] - random.randint(4, 6)))

    return vals


def _pick_start_time(time_mode: str) -> datetime:
    now_date = datetime.now(timezone.utc).date()
    hour = random.randint(0, 3) if time_mode == "night" else random.randint(10, 15)
    minute = random.randint(0, 45)
    return datetime(now_date.year, now_date.month, now_date.day, hour, minute, 0, tzinfo=timezone.utc)


def build_dynamic_patrol(scenario_name: str) -> List[FrameInput]:
    raw = load_raw_scenarios()
    if scenario_name not in raw:
        raise ValueError(f"Unknown scenario: {scenario_name}")

    spec = raw[scenario_name]
    pool = list(spec.get("pool", []))

    # Match events from the pool to the 4-zone waypoint circuit
    frames: List[FrameInput] = []
    batteries = _build_battery_series(len(WAYPOINT_CIRCUIT), spec.get("battery_mode", "healthy"))
    current_time = _pick_start_time(spec.get("time_mode", "day"))
    base_frame_id = random.randint(200, 750)
    alt_fault_chance = float(spec.get("altitude_fault_chance", 0.0))
    altitude_fault_injected = False

    for idx, target_zone in enumerate(WAYPOINT_CIRCUIT):
        candidates = [e for e in pool if e.get("zone") == target_zone]
        ev = random.choice(candidates) if candidates else pool[idx % len(pool)]

        lat, lon = ZONE_COORDS.get(target_zone, (28.6139, 77.2090))
        lat = round(lat + random.uniform(-0.0002, 0.0002), 5)
        lon = round(lon + random.uniform(-0.0002, 0.0002), 5)

        desc = ev["description"]
        objs = list(ev.get("detected_objects", []))

        # Check for altitude drop anomalies
        trigger_alt_drop = bool(ev.get("force_low_altitude")) or (
            not altitude_fault_injected and idx in (1, 2) and random.random() < alt_fault_chance
        )

        if trigger_alt_drop:
            altitude_m = round(random.uniform(3.4, 7.8), 1)
            altitude_fault_injected = True
            if "altitude" not in desc.lower() and "downdraft" not in desc.lower():
                desc = f"{desc} Sudden downdraft dropped drone altitude to {altitude_m}m."
        else:
            altitude_m = random.choice(STANDARD_ALTITUDE_CHOICES)

        frames.append(
            FrameInput(
                frame_id=base_frame_id + idx,
                timestamp=current_time,
                telemetry=Telemetry(
                    zone=target_zone,
                    altitude_m=altitude_m,
                    lat=lat,
                    lon=lon,
                    battery_pct=batteries[idx],
                ),
                description=desc,
                detected_objects=objs,
            )
        )
        current_time += timedelta(minutes=random.randint(2, 4), seconds=random.choice([0, 15, 30]))

    return frames