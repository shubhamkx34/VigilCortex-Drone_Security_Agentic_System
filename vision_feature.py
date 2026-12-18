import os
import base64
import certifi
from typing import List
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
load_dotenv()

#*****************************************************************************************************************************
# Vision Output Schema
class VisionResult(BaseModel):
    description: str
    detected_objects: List[str]


#*****************************************************************************************************************************
# Vision Model Setup
VISION_MODEL = "gemini-3.5-flash-lite"

vision_llm = ChatGoogleGenerativeAI(
    model=VISION_MODEL,
    google_api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"),
    temperature=0,
    max_output_tokens=300,
).with_structured_output(VisionResult)


#*****************************************************************************************************************************
# Analyze Single Drone Image Frame
def analyze_image_bytes(image_bytes: bytes, mime_type: str = "image/jpeg") -> VisionResult:
    encoded = base64.b64encode(image_bytes).decode("utf-8")

    msg = HumanMessage(
        content=[
            {
                "type": "text",
                "text": (
                    "You are a drone security vision system. "
                    "Return a 1-sentence security description of this frame and a lowercase list "
                    "of visible objects (e.g., ['person', 'truck', 'car'])."
                ),
            },
            {
                "type": "image_url",
                "image_url": f"data:{mime_type};base64,{encoded}",
            },
        ]
    )
    return vision_llm.invoke([msg])