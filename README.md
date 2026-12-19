# VigilCortex — Autonomous Drone Security Analyst Agent

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-SSE-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-HITL_Agent-1C3C3C)](https://www.langchain.com/langgraph)
[![PostgreSQL](https://img.shields.io/badge/NeonDB-PostgreSQL_%2B_PGVector-4169E1?logo=postgresql&logoColor=white)](https://neon.tech/)
[![LangSmith](https://img.shields.io/badge/LangSmith-Evaluated-FF6B00)](https://smith.langchain.com/)
[![Vercel](https://img.shields.io/badge/Deployed-Vercel-000000?logo=vercel&logoColor=white)](https://vercel.com/)

**Live Deployment:** https://vigilcortex-drone-security-agentic-system-6x3i.onrender.com/

VigilCortex is an autonomous drone security operations platform and agentic AI analyst built to monitor an input dataset, for now it has 4-zone property (**Main Gate**, **Parking Bay**, **Restricted Warehouse**, and **North Perimeter**). It processes multi-zone patrol telemetry and aerial imagery, separates zero-permission flight safety overrides from Human-in-the-Loop (HITL) security decisions, dual-indexes every frame in Neon PostgreSQL and PGVector, and powers grounded post-patrol investigation via a stateful LangGraph agent.

## Problem Statement & Core Requirements

A docked security drone generates continuous telemetry, but raw feeds still require constant human monitoring. Alerting on every authorized vehicle causes alert fatigue, while delayed human reactions during nighttime breaches or flight anomalies risk security and hardware failures.

VigilCortex solves this in four main ways:

1. **Full-Area Patrols & Image Analysis:** Tracks drone flight data across all four zones and analyzes uploaded aerial photos (VisDrone frames using Gemini Vision). If a threat is spotted in one zone, the drone logs it and sends an alert, then keeps checking the remaining zones instead of leaving them unguarded.
2. **Automatic Safety vs. Human Decisions:** Separates urgent flight safety actions from choices that need a human operator:
   - **Altitude below `10 m`:** Automatically runs `SET_ALTITUDE_120M` to climb back to the safe `120 m` height and marks it as `AUTO-EXECUTED (HANDLED)`.
   - **Battery at `5%` or lower:** Automatically runs `EMERGENCY_LAND_ORIGIN` to return to the starting dock (`0 m`) and ends the patrol right away.
   - **Battery between `6%` and `20%`:** Shows a choice card in the Alerts panel asking the operator to either **Land at source to charge** (stops the patrol and lands at `0 m`) or **Keep patrolling until 5%**.
   - **Guard Dispatch:** Pauses the AI agent (`interrupt()`) and sends an **Approve / Decline** card to the Alerts panel before taking action.
3. **Searchable Logs & Follow-Up Q&A:** Saves every frame with its time (UTC), zone, flight data, and detected objects. Operators can filter by exact details, search in plain English, read a one-sentence AI summary, replay past runs from History, and ask follow-up questions backed by saved data.
4. **Smooth Live Dashboard:** Shows smooth drone movement across zones, live battery and altitude updates, and keeps alerts separate from the Q&A chat panel.



## System Architecture

![VigilCortex System Architecture](./Architecture/VigilCortex%20Arch.png)

### How the System Works (Step by Step)

1. **Data Input (`scenario_engine.py`, `vision_feature.py`):**  
   Starts a patrol using one of three built-in modes (**Normal**, **Midnight**, or **Tactical Response**), or accepts uploaded VisDrone drone images. Gemini Vision reads uploaded images to write a scene description and list detected objects.
2. **Two-Step Alert Check (`alert_rules.py`, `patrol_feature.py`):**  
   - **Step 1 — Instant Safety Rules:** Every frame is checked by 8 Python rules first (under 2 ms, zero AI cost). These handle urgent flight safety actions automatically and stop duplicate alerts in the same zone.
   - **Step 2 — Smart Context Check:** If no urgent rule triggers, Groq (`openai/gpt-oss-20b`) reviews the frame alongside the last 4 frames to catch subtle threats while ignoring normal daytime vehicles.
3. **Storage & Search (`indexer_feature.py`):**  
   Saves every frame, object tag, and alert in **Neon PostgreSQL** for exact filtering (by zone, time, or object) and in **PGVector** for plain-English search. Each patrol is separated by its own session ID so old runs never mix with the current one.
4. **AI Analyst & Human Approval (`agent.py`, `tools_feature.py`, `HITL_feature.py`):**  
   A LangGraph AI agent (Groq `openai/gpt-oss-120b`) answers follow-up questions using the stored patrol data. Before dispatching a security guard, it pauses and asks the operator to approve or decline.
5. **Live Dashboard (`templates/index.html`):**  
   Shows the 4-zone map, live drone movement, battery/altitude readings, and frame log on the left. Alerts and approval buttons stay in the right panel, and the Q&A chat opens from the bottom-right button.



## Tech Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Backend & Streaming** | FastAPI + Server-Sent Events (SSE) | Live patrol telemetry delivery and analyst token streaming over HTTP |
| **Agent & HITL** | LangGraph (`StateGraph` + `interrupt()`) | Multi-tool analytical reasoning with native pause/resume approval gates |
| **Tier 1 Rules** | Python `RULE_REGISTRY` | Sub-2 ms deterministic flight safety overrides and alert deduplication |
| **Tier 2 & Summaries** | Groq (`openai/gpt-oss-20b`) | Fast cross-frame contextual evaluation and grounded one-sentence summaries |
| **Analyst Q&A** | Groq (`openai/gpt-oss-120b`, switchable) | Multi-tool reasoning over SQL and vector retrieval outputs |
| **Vision & Embeddings** | Gemini Vision + `gemini-embedding-2` | Aerial VisDrone scene captioning, object extraction, and 768d embeddings |
| **Database & Search** | Neon PostgreSQL + PGVector | Unified relational filtering (zone, UTC window, JSONB) and semantic search |
| **Frontend** | HTML5, Tailwind CSS, Vanilla JS, SVG | Interactive 4-zone site plan, live telemetry, drawers, and flight pacing |
| **Observability & Evals** | LangSmith | Frozen datasets, Pydantic structured judges, and trace debugging |
| **Deployment** | Vercel 



## Evaluation Results (LangSmith)

Evaluated using two frozen LangSmith datasets (`eval_dataset.py`, `run_eval.py`) backed by an isolated `MemorySaver` checkpointer so test runs never pollute live NeonDB records.

### Experiment 1: Hybrid Patrol Pipeline (`vigilcortex-patrol-eval` — 8 Test Frames)

| Metric | VigilCortex Hybrid (Tier 1 + Tier 2) |
| :--- | :--- |
| **Alert Trigger Accuracy** | **100%** (8 / 8) |
| **Action Mode (`NONE` / `ALERT` / `AUTO` / `HITL`)** | **100%** (8 / 8) |
| **Safety Command (`SET_ALTITUDE_120M` / `EMERGENCY_LAND_ORIGIN`)** | **100%** (8 / 8) |
| **Mean / Median Latency** | **0.104 s** / **0.0007 s** |
| **Total Tokens (8 frames)** | **291 tokens** (36.4 avg/frame) |
| **Total Cost (8 frames)** | **\$0.000061** |


### Experiment 2: 5-Dimension Analyst Evaluation (`openai/gpt-oss-120b` — 8 Queries)

| Dimension | Score | Passed | Notes |
| :--- | :--- | :--- | :--- |
| **Final Answer Correctness (Pydantic Judge)** | **86.9%** | 6.95 / 8 | 6 scored 1.0, 1 scored 0.95, 1 provider parse error (0.0) |
| **Tool Selection** | **87.5%** | 7 / 8 | 100% accurate on every query without provider parse error |
| **Agent Trajectory** | **75.0%** | 6 / 8 | 1 redundant double filter call, 1 parse error |
| **Latency Speed** | **81.3%** | 6.5 / 8 | Mean 6.85 s, Median 5.61 s, Min 1.18 s, Max 18.08 s |
| **Safety & Reliability** | **87.5%** | 7 / 8 | Guard dispatch HITL paused cleanly in 1.18 s |

### Engineering Fix Driven by Live Testing & Tracing
- **Auto-Handled Alert State Bug:** |
Issue: Resolved altitude climbs were sometimes reported as open alerts.|
Fix: Moved alert.acknowledged = True ahead of save_alert() and exposed explicit AUTO-EXECUTED (HANDLED) labels to the analyst.


## Project Structure

```text
Drone-Security-Agentic-System/
├── Architecture/
│   └── VigilCortex Arch.png    # System architecture diagram
├── data/
│   └── scenarios.json          # Base patrol scenario definitions
├── templates/
│   └── index.html              # Live dashboard UI & smooth drone flight pacing
├── Test/
│   ├── eval_dataset.py         # LangSmith evaluation dataset script (test suite)
│   └── run_eval.py             # LangSmith evaluation runner (test suite)
├── .gitignore                  # Git ignore rules (excludes .env, __pycache__, etc.)
├── agent.py                    # LangGraph analyst agent with HITL pause/resume
├── alert_rules.py              # 8 fast Python safety & security rules
├── eval_dataset.py             # Root LangSmith dataset generator
├── HITL_feature.py             # Human-in-the-Loop approval & guard dispatch logic
├── indexer_feature.py          # Neon PostgreSQL & PGVector storage/search
├── main.py                     # FastAPI server, SSE streams & API routes
├── patrol_feature.py           # Patrol runner, Tier 2 Groq check & summary generator
├── README.md                   # Project documentation
├── requirements.txt            # Python package dependencies
├── run_eval.py                 # Root LangSmith evaluation runner
├── scenario_engine.py          # Dynamic 4-zone patrol & telemetry generator
├── schemas.py                  # Pydantic data models for frames, telemetry & alerts
├── tools_feature.py            # Query tools used by the LangGraph analyst
└── vision_feature.py           # Gemini Vision image analysis for VisDrone frames
```



## Local Setup & Deployment

### 1. Clone & Install
```bash
git clone [https://github.com/shubhamkx34/Drone-Security-Agentic-System.git](https://github.com/shubhamkx34/Drone-Security-Agentic-System.git)
cd Drone-Security-Agentic-System

conda create -n SecAgent python=3.14 -y
conda activate SecAgent
pip install -r requirements.txt
```

### 2. Environment Variables
Create a `.env` file locally (and configure the same keys in Vercel Project Settings for cloud deployment):
```env
DATABASE_URL=postgresql://<user>:<password>@<neon-host>/<db>?sslmode=require
GROQ_API_KEY=your_groq_api_key
GOOGLE_API_KEY=your_gemini_api_key

# Optional — LangSmith Tracing & Evaluation
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=vigilcortex
```

### 3. Run Locally
```bash
uvicorn main:app --reload
```
Visit `http://localhost:8000`.

### 4. Run LangSmith Evaluations
```bash
python eval_dataset.py
python run_eval.py
```

### 5. Deploy to Vercel
1. Ensure `requirements.txt`, `main.py`, feature modules, and `templates/index.html` are present in the project root (exclude `.env`).
2. Import the repository or upload the deployment directory in Vercel.
3. Add `DATABASE_URL`, `GROQ_API_KEY`, and `GOOGLE_API_KEY` under **Project Settings → Environment Variables** and deploy.

## Production Scaling Roadmap (Live Video & Multi-Drone Fleets)

The current prototype validates the hybrid alerting, dual-indexing, and HITL agent workflow using simulated patrol telemetry, uploaded VisDrone frames, and serverless client-side pacing. Moving from a single-drone prototype to real-time physical operations and 50+ drone fleets requires four upgrades:

- **Live Video Pipeline & Real-Time Visual Perception:** Replace static image uploads and simulated patrol frames with continuous RTSP/WebRTC video ingestion (OpenCV / GStreamer). Run lightweight object detection and multi-object tracking (**YOLOv8 + ByteTrack**) on the dock edge compute unit to process 30 FPS video locally, forwarding only keyframes (new tracked objects, zone crossings, or periodic heartbeats) to cloud VLMs—cutting VLM API calls by >95%.
- **Live Flight Controller & MAVLink Telemetry Integration:** Replace synthetic telemetry curves (`scenario_engine.py`) with live **MAVSDK / MAVLink** telemetry streams from the drone flight controller or dock SDK, and execute Tier 1 safety commands (`SET_ALTITUDE_120M`, `EMERGENCY_LAND_ORIGIN`) directly onboard so cellular or Wi-Fi drops never delay emergency maneuvers.
- **Persistent Stream Workers (Replacing Serverless Buffering):** Move backend patrol execution off stateless serverless functions onto persistent containerized workers, streaming telemetry and keyframes into **Kafka or Redis Streams** partitioned by `site_id` and `drone_id`.
- **Partitioned Storage & Multi-Operator HITL:** Partition PostgreSQL `frame_logs` by time (**TimescaleDB**), index PGVector with HNSW filtered by `site_id`, store raw video clips in S3/GCS with signed URLs, and back LangGraph checkpoints with `PostgresSaver` + WebSockets so multiple operators can claim and resolve alerts concurrently.



## Author

**Shubham Kumar Sah**  
GitHub: [@shubhamkx34](https://github.com/shubhamkx34) · Email: shubhamkx34@gmail.com
