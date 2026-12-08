import os
import certifi
from datetime import datetime
from typing import List, Optional
from dotenv import load_dotenv
import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres.vectorstores import PGVector
from schemas import Alert, FrameInput

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
load_dotenv()

#*****************************************************************************************************************************
# Database & PGVector Connection
RAW_DB_URL = os.environ["DATABASE_URL"]
if RAW_DB_URL.startswith("postgres://"):
    CONNECTION_STRING = RAW_DB_URL.replace("postgres://", "postgresql+psycopg://", 1)
elif RAW_DB_URL.startswith("postgresql://"):
    CONNECTION_STRING = RAW_DB_URL.replace("postgresql://", "postgresql+psycopg://", 1)
else:
    CONNECTION_STRING = RAW_DB_URL

COLLECTION_NAME = "vigilcortex_frames"

#*****************************************************************************************************************************
# Embedding Model (Gemini)
google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

embeddings_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2",
    google_api_key=google_api_key,
    output_dimensionality=768,
)

#*****************************************************************************************************************************
# PGVector Store (for Semantic Search & Q&A)
vector_store = PGVector(
    embeddings=embeddings_model,
    collection_name=COLLECTION_NAME,
    connection=CONNECTION_STRING,
    use_jsonb=True,
    engine_args={
        "pool_pre_ping": True,
        "pool_recycle": 240,
    },
)

#*****************************************************************************************************************************
# PostgreSQL Tables Setup & Safe Schema Migration
def get_db_conn():
    return psycopg.connect(RAW_DB_URL, row_factory=dict_row)


def init_db():
    with get_db_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS patrol_sessions (
                session_id TEXT PRIMARY KEY,
                scenario_name TEXT NOT NULL,
                summary TEXT,
                created_at TIMESTAMPTZ DEFAULT NOW()
            );
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS frame_logs (
                id SERIAL PRIMARY KEY,
                session_id TEXT NOT NULL,
                frame_id INTEGER NOT NULL,
                timestamp TIMESTAMPTZ NOT NULL,
                zone TEXT NOT NULL,
                altitude_m REAL NOT NULL,
                battery_pct INTEGER NOT NULL,
                detected_objects JSONB NOT NULL,
                description TEXT NOT NULL
            );
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                alert_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                frame_id INTEGER NOT NULL,
                timestamp TIMESTAMPTZ NOT NULL,
                severity TEXT NOT NULL,
                rule_name TEXT NOT NULL,
                reason TEXT NOT NULL,
                recommended_action TEXT NOT NULL,
                acknowledged BOOLEAN DEFAULT FALSE,
                action_mode TEXT DEFAULT 'ALERT_ONLY',
                system_command TEXT,
                hitl_options JSONB DEFAULT '[]'::jsonb,
                hitl_decision TEXT,
                origin_zone TEXT
            );
        """)
        # Safe migrations for pre-existing tables
        conn.execute("ALTER TABLE alerts ADD COLUMN IF NOT EXISTS action_mode TEXT DEFAULT 'ALERT_ONLY';")
        conn.execute("ALTER TABLE alerts ADD COLUMN IF NOT EXISTS system_command TEXT;")
        conn.execute("ALTER TABLE alerts ADD COLUMN IF NOT EXISTS hitl_options JSONB DEFAULT '[]'::jsonb;")
        conn.execute("ALTER TABLE alerts ADD COLUMN IF NOT EXISTS hitl_decision TEXT;")
        conn.execute("ALTER TABLE alerts ADD COLUMN IF NOT EXISTS origin_zone TEXT;")
        conn.commit()


#*****************************************************************************************************************************
# Session & Save Functions
def create_session(session_id: str, scenario_name: str):
    with get_db_conn() as conn:
        conn.execute(
            "INSERT INTO patrol_sessions (session_id, scenario_name) VALUES (%s, %s) ON CONFLICT DO NOTHING;",
            (session_id, scenario_name),
        )
        conn.commit()


def save_session_summary(session_id: str, summary: str):
    with get_db_conn() as conn:
        conn.execute(
            "UPDATE patrol_sessions SET summary = %s WHERE session_id = %s;",
            (summary, session_id),
        )
        conn.commit()


def index_frame(session_id: str, frame: FrameInput):
    with get_db_conn() as conn:
        conn.execute(
            """
            INSERT INTO frame_logs (
                session_id, frame_id, timestamp, zone,
                altitude_m, battery_pct, detected_objects, description
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
            """,
            (
                session_id,
                frame.frame_id,
                frame.timestamp,
                frame.telemetry.zone,
                frame.telemetry.altitude_m,
                frame.telemetry.battery_pct,
                Jsonb(frame.detected_objects),
                frame.description,
            ),
        )
        conn.commit()

    objects_text = ", ".join(frame.detected_objects) if frame.detected_objects else "none"
    content = (
        f"Frame {frame.frame_id} | Time: {frame.timestamp.isoformat()} | "
        f"Zone: {frame.telemetry.zone} | Altitude: {frame.telemetry.altitude_m}m | "
        f"Battery: {frame.telemetry.battery_pct}% | Objects: {objects_text} | "
        f"Activity: {frame.description}"
    )

    doc = Document(
        page_content=content,
        metadata={
            "session_id": session_id,
            "frame_id": frame.frame_id,
            "zone": frame.telemetry.zone,
            "timestamp": frame.timestamp.isoformat(),
        },
    )
    vector_store.add_documents([doc])


def save_alert(session_id: str, alert: Alert):
    with get_db_conn() as conn:
        conn.execute(
            """
            INSERT INTO alerts (
                alert_id, session_id, frame_id, timestamp, severity,
                rule_name, reason, recommended_action, acknowledged,
                action_mode, system_command, hitl_options, hitl_decision, origin_zone
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (alert_id) DO NOTHING;
            """,
            (
                alert.alert_id,
                session_id,
                alert.frame_id,
                alert.timestamp,
                alert.severity,
                alert.rule_name,
                alert.reason,
                alert.recommended_action,
                alert.acknowledged,
                alert.action_mode,
                alert.system_command,
                Jsonb(alert.hitl_options),
                alert.hitl_decision,
                alert.origin_zone,
            ),
        )
        conn.commit()


#*****************************************************************************************************************************
# Query & Search Functions
def search_frames_filter(
    session_id: Optional[str] = None,
    object_type: Optional[str] = None,
    zone: Optional[str] = None,
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
) -> List[dict]:
    conditions = []
    params = []

    if session_id:
        conditions.append("session_id = %s")
        params.append(session_id)
    if object_type:
        conditions.append("detected_objects ? %s")
        params.append(object_type.lower())
    if zone:
        conditions.append("zone = %s")
        params.append(zone)
    if start_time:
        conditions.append("timestamp >= %s")
        params.append(start_time)
    if end_time:
        conditions.append("timestamp <= %s")
        params.append(end_time)

    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"SELECT * FROM frame_logs {where_sql} ORDER BY timestamp ASC;"

    with get_db_conn() as conn:
        return conn.execute(sql, params).fetchall()


def search_frames_semantic(query: str, session_id: Optional[str] = None, k: int = 4) -> List[Document]:
    filter_dict = {"session_id": session_id} if session_id else None
    return vector_store.similarity_search(query, k=k, filter=filter_dict)


def get_alerts(session_id: Optional[str] = None) -> List[dict]:
    with get_db_conn() as conn:
        if session_id:
            return conn.execute(
                "SELECT * FROM alerts WHERE session_id = %s ORDER BY timestamp DESC;",
                (session_id,),
            ).fetchall()
        return conn.execute("SELECT * FROM alerts ORDER BY timestamp DESC;").fetchall()


def acknowledge_alert(alert_id: str) -> bool:
    with get_db_conn() as conn:
        cur = conn.execute(
            "UPDATE alerts SET acknowledged = TRUE WHERE alert_id = %s;",
            (alert_id,),
        )
        conn.commit()
        return cur.rowcount > 0


def resolve_alert_hitl(alert_id: str, decision: str, system_command: str) -> Optional[dict]:
    with get_db_conn() as conn:
        row = conn.execute(
            """
            UPDATE alerts
            SET hitl_decision = %s,
                system_command = %s,
                acknowledged = TRUE
            WHERE alert_id = %s
            RETURNING *;
            """,
            (decision, system_command, alert_id),
        ).fetchone()
        conn.commit()
        return row


#*****************************************************************************************************************************
# Patrol History & Manual Reset
def get_sessions_history() -> List[dict]:
    sql = """
        SELECT
            s.session_id,
            s.scenario_name,
            s.summary,
            s.created_at,
            COUNT(DISTINCT f.id) AS frame_count,
            COUNT(DISTINCT a.alert_id) AS alert_count,
            COUNT(DISTINCT CASE WHEN a.severity = 'CRITICAL' THEN a.alert_id END) AS critical_count
        FROM patrol_sessions s
        LEFT JOIN frame_logs f ON s.session_id = f.session_id
        LEFT JOIN alerts a ON s.session_id = a.session_id
        GROUP BY s.session_id, s.scenario_name, s.summary, s.created_at
        ORDER BY s.created_at DESC;
    """
    with get_db_conn() as conn:
        return conn.execute(sql).fetchall()


def get_session_details(session_id: str) -> dict:
    with get_db_conn() as conn:
        session = conn.execute(
            "SELECT * FROM patrol_sessions WHERE session_id = %s;",
            (session_id,),
        ).fetchone()
        frames = conn.execute(
            "SELECT * FROM frame_logs WHERE session_id = %s ORDER BY timestamp ASC;",
            (session_id,),
        ).fetchall()
        alerts = conn.execute(
            "SELECT * FROM alerts WHERE session_id = %s ORDER BY timestamp DESC;",
            (session_id,),
        ).fetchall()

    return {
        "session": session,
        "frames": frames,
        "alerts": alerts,
    }


def reset_db():
    with get_db_conn() as conn:
        conn.execute("TRUNCATE TABLE patrol_sessions, frame_logs, alerts RESTART IDENTITY;")
        conn.commit()

    try:
        vector_store.delete_collection()
    except Exception:
        pass
    vector_store.create_collection()