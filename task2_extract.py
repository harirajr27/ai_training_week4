import os
import time
from typing import Literal
from pydantic import BaseModel, Field, ValidationError
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

class TicketInfo(BaseModel):
    customer_name: str
    product: str
    issue_type: Literal["Billing", "Technical", "Account"]
    urgency: int = Field(ge=1, le=5)
    summary: str

def extract_ticket(raw_text: str, force_invalid_first: bool = False) -> dict:
    base_prompt = f"""
    Extract ticket details into JSON with exact keys:
    customer_name (string), product (string), issue_type ("Billing" | "Technical" | "Account"), urgency (integer 1-5), summary (string).
    
    Ticket: {raw_text}
    """
    current_prompt = base_prompt

    for attempt in range(1, 4):
        try:
            if force_invalid_first and attempt == 1:
                raw_json = '{"customer_name": "Rahul", "product": "Pro Plan", "issue_type": "Billing", "urgency": 9, "summary": "Charged twice"}'
            else:
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=current_prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.0,
                    ),
                )
                raw_json = response.text

            validated = TicketInfo.model_validate_json(raw_json)
            print(f"Attempt {attempt}: success")
            return {"status": "success", "data": validated.model_dump()}

        except ValidationError as ve:
            err_msg = ve.errors()[0]["msg"]
            print(f"Attempt {attempt}: validation error ({err_msg})")
            current_prompt = f"{base_prompt}\n\nYour previous JSON failed validation: {ve}\nFix the JSON and strictly follow all field constraints."
            time.sleep(1)

    return {"status": "failed", "error": "Max retries (3) exceeded due to validation errors", "raw_text": raw_text}

if __name__ == "__main__":
    tickets = [
        "Hi, I'm Rahul from Acme. My Pro Plan was charged twice today, please refund urgently!",
        "This is Priya. Our CloudSync desktop app keeps crashing with error 500 whenever we sync.",
        "Hello, I am Karthik using TeamHub. Can you update my account email to karthik@newdomain.com?",
        "Sneha here—DataFlow API is completely down in production for all our users right now!",
        "Hi, I'm Arjun on Starter Plan. Just wondering how to add a new team member when we grow next month."
    ]

    for i, t in enumerate(tickets, 1):
        print(f"\n--- Ticket {i} ---")
        result = extract_ticket(t, force_invalid_first=(i == 1))
        print("Result:", result)
        time.sleep(4.2)
