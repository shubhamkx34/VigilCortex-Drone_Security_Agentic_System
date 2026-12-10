import os
import atexit
import certifi
from typing import TypedDict, Annotated
from dotenv import load_dotenv

from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool
from psycopg.rows import dict_row

from langchain_core.messages import BaseMessage, SystemMessage, AIMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableConfig
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

from tools_feature import search_patrol_logs, filter_patrol_frames, list_security_alerts
from HITL_feature import dispatch_security_response

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
load_dotenv()

DEFAULT_MODEL = "openai/gpt-oss-120b"

ALLOWED_MODELS = {
    "GPT-OSS 120B": "openai/gpt-oss-120b",
    "GPT-OSS 20B": "openai/gpt-oss-20b",
    "Gemini 3.5 Flash-Lite": "gemini-3.5-flash-lite",
}

#*****************************************************************************************************************************
def get_llm(model_id: str):
    if "gemini" in model_id.lower():
        return ChatGoogleGenerativeAI(
            model=model_id,
            google_api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"),
            max_output_tokens=1500,
            max_retries=3,
        )

    return ChatGroq(
        model=model_id,
        temperature=0,
        reasoning_effort="low",
        max_tokens=1500,
    )


#*****************************************************************************************************************************
# Tools & Graph State
tools = [
    search_patrol_logs,
    filter_patrol_frames,
    list_security_alerts,
    dispatch_security_response,
]


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


#*****************************************************************************************************************************
# Node 1: Security Analyst Chat Node
def chat_node(state: ChatState, config: RunnableConfig):
    cfg = config.get("configurable", {})
    model_id = cfg.get("model_id", DEFAULT_MODEL)
    active_session_id = cfg.get("session_id", "")

    active_llm = get_llm(model_id)
    llm_with_tools = active_llm.bind_tools(tools)

    system_message = SystemMessage(
        content=(
            f"You are VigilCortex, an Autonomous Drone Security Analyst Agent powered by {model_id}. "
            f"Active patrol session_id: '{active_session_id}'.\n\n"
            "STRICT GROUNDING RULES (MANDATORY):\n"
            "- You MUST call `filter_patrol_frames`, `search_patrol_logs`, or `list_security_alerts` BEFORE answering ANY question about frames, objects, zones, timelines, or alerts.\n"
            "- NEVER guess, assume, or invent frame IDs, timestamps, zones, objects, or alert IDs.\n"
            "- Report ONLY facts explicitly returned by your tool outputs. If tools return no records, state clearly that no patrol data is indexed for this query yet.\n"
            "- Never output raw internal tool tags like `【functions...】`.\n\n"
            "Tools & routing:\n"
            "- `filter_patrol_frames`: Use for listing or counting objects ('truck', 'person') or checking specific zones.\n"
            "- `search_patrol_logs`: Use for semantic questions about activities, timelines, or frame details.\n"
            "- `list_security_alerts`: Use to inspect triggered alerts, severities, and recommended actions.\n"
            "- `dispatch_security_response` (HITL guardrail): Use ONLY when the operator explicitly asks to dispatch guards, activate deterrents, or return the drone to dock.\n"
            "- Always pass `session_id`='{active_session_id}' to tools when it is non-empty.\n\n"
            "Formatting:\n"
            "- Clean Markdown only. Start with a 1-sentence direct answer, followed by concise bullet points citing exact frame IDs and timestamps."
        )
    )

    recent_messages = trim_messages(
        state["messages"],
        max_tokens=2000,
        token_counter=count_tokens_approximately,
        strategy="last",
        start_on="human",
        include_system=False,
    )

    # Sanitize AIMessages for safe mid-conversation model switching
    sanitized_messages = []
    for msg in recent_messages:
        if isinstance(msg, AIMessage):
            sanitized_messages.append(AIMessage(content=msg.content, tool_calls=msg.tool_calls))
        else:
            sanitized_messages.append(msg)

    response = llm_with_tools.invoke([system_message, *sanitized_messages])
    return {"messages": [response]}


#*****************************************************************************************************************************
# Node 2: Tool Node & Postgres Checkpointer
tool_node = ToolNode(tools)

DATABASE_URL = os.getenv("DATABASE_URL")
pool = ConnectionPool(
    conninfo=DATABASE_URL,
    max_size=10,
    max_idle=240,
    check=ConnectionPool.check_connection,
    kwargs={
        "autocommit": True,
        "row_factory": dict_row,
        "prepare_threshold": 0,
    },
)
atexit.register(pool.close)

checkpoint = PostgresSaver(pool)
checkpoint.setup()

#*****************************************************************************************************************************
# Compile Graph
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpoint)