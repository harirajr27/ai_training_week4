# Day 6 Weekly Assessment: Integrated Support & RAG API

A complete customer support and RAG assistant built with FastAPI, Pydantic, SQLite, and Google Gemini.

## Features & Tasks Covered
- **Task 1 (Prompt Engineering & Golden Dataset):** Versioned classifier prompts (`v1` vs 6-part `v2`) evaluated against a 12-ticket golden dataset (`golden.jsonl`).
- **Task 2 (Structured Output & Retry):** Extracts `TicketInfo` via Pydantic validation (`urgency` 1–5) with a 3-attempt self-correcting retry loop.
- **Task 3 (Tool Calling):** Supports `get_customer(customer_id)` and `get_order_status(order_id)` (SQLite) with safe error handling for unknown IDs and invalid tools.
- **Task 4 (RAG & Multi-Turn Chat API):**
  - `POST /ask`: Answers strictly from `product_manual.pdf` with page citations (`{"sources": [{"page": 7}]}`) or refuses when missing.
  - `POST /classify`: Combines `v2` classification with structured `TicketInfo` extraction.
  - `POST /chat`: Multi-turn session memory with dynamic tool calling.
- **Task 5 (Automated Pytest Suite):** 5 end-to-end tests covering classification, extraction, tool calling, in-manual citations, and out-of-manual refusals (`5 passed`).

## Setup & Run

```bash
pip install fastapi uvicorn google-genai pydantic python-dotenv pypdf langchain-text-splitters reportlab pytest httpx
```

Create a `.env` file in `day_6_assessment/`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Start the API server:
```bash
uvicorn task4_rag_api:app --reload
```

Run the test suite:
```bash
pytest test_suite.py -v
```
