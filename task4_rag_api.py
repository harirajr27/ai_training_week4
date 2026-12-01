import os
import json
import math
from pathlib import Path
from typing import Literal
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from fastapi import FastAPI
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from dotenv import load_dotenv
from task3_tools import init_orders_db, get_customer, get_order_status, execute_tool_safely

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
VECTOR_STORE_PATH = Path("vector_store.json")

def embed_texts(texts: list[str]) -> list[list[float]]:
    res = client.models.embed_content(
        model="gemini-embedding-001",
        contents=texts,
    )
    return [e.values for e in res.embeddings]

def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

def index_manual(pdf_path: str = "product_manual.pdf") -> list[dict]:
    if VECTOR_STORE_PATH.exists():
        return json.loads(VECTOR_STORE_PATH.read_text(encoding="utf-8"))
    reader = PdfReader(pdf_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for chunk in splitter.split_text(text):
            chunks.append({"text": chunk, "page": page_num})
    embeddings = embed_texts([c["text"] for c in chunks])
    for c, emb in zip(chunks, embeddings):
        c["embedding"] = emb
    VECTOR_STORE_PATH.write_text(json.dumps(chunks), encoding="utf-8")
    return chunks

init_orders_db()
VECTOR_CHUNKS = index_manual()

app = FastAPI(title="Day 6 Integrated RAG & Support API")
chat_sessions: dict[str, list[types.Content]] = {}

class AskRequest(BaseModel):
    question: str

class ClassifyRequest(BaseModel):
    ticket: str

class TicketInfo(BaseModel):
    customer_name: str
    product: str
    issue_type: Literal["Billing", "Technical", "Account"]
    urgency: int = Field(ge=1, le=5)
    summary: str

class ChatRequest(BaseModel):
    session_id: str
    message: str

@app.post("/ask")
def ask_manual(req: AskRequest):
    q_emb = embed_texts([req.question])[0]
    scored = []
    for c in VECTOR_CHUNKS:
        score = cosine_similarity(q_emb, c["embedding"])
        scored.append((score, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:2]

    if not top or top[0][0] < 0.55:
        return {"answer": "I don't know based on the provided manual.", "sources": []}

    context = "\n\n".join([f"[Page {c['page']}]: {c['text']}" for _, c in top])
    prompt = f"""
    Answer the question using ONLY the manual excerpts below.
    If the answer is not explicitly stated in the excerpts, reply ONLY with: "I don't know based on the provided manual."
    
    Manual Excerpts:
    {context}
    
    Question: {req.question}
    """
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.0),
    )
    ans = response.text.strip()
    if "don't know based on the provided manual" in ans.lower():
        return {"answer": "I don't know based on the provided manual.", "sources": []}

    pages = sorted(list({c["page"] for _, c in top}))
    return {"answer": ans, "sources": [{"page": p} for p in pages]}

@app.post("/classify")
def classify_ticket(req: ClassifyRequest):
    template = Path("prompts/classifier_v2.txt").read_text(encoding="utf-8")
    cat_prompt = template.format(ticket=req.ticket)
    cat_res = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=cat_prompt,
        config=types.GenerateContentConfig(temperature=0.0),
    )
    category = cat_res.text.strip().strip(".")

    extract_prompt = f"""
    Extract ticket details into JSON with exact keys:
    customer_name (string), product (string), issue_type ("Billing" | "Technical" | "Account"), urgency (integer 1-5), summary (string).
    Use "{category}" as issue_type if applicable.
    
    Ticket: {req.ticket}
    """
    ext_res = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=extract_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=TicketInfo,
            temperature=0.0,
        ),
    )
    return {"category": category, "extracted": ext_res.parsed.model_dump()}

@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    if req.session_id not in chat_sessions:
        chat_sessions[req.session_id] = []

    history = chat_sessions[req.session_id]
    history.append(types.Content(role="user", parts=[types.Part.from_text(text=req.message)]))

    config = types.GenerateContentConfig(
        tools=[get_customer, get_order_status],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.0,
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=history,
        config=config,
    )

    tools_called = []
    while response.function_calls:
        history.append(response.candidates[0].content)

        tool_parts = []
        for fc in response.function_calls:
            tools_called.append(fc.name)
            result = execute_tool_safely(fc.name, dict(fc.args))
            tool_parts.append(types.Part.from_function_response(name=fc.name, response=result))
        history.append(types.Content(role="user", parts=tool_parts))
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=history,
            config=config,
        )

    history.append(response.candidates[0].content)


    return {
        "session_id": req.session_id,
        "reply": response.text.strip(),
        "tools_used": tools_called,
    }
