import os
import sqlite3
import time
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

CUSTOMERS_DB = {
    1: {"customer_id": 1, "name": "Rahul Sharma", "plan": "Starter"},
    2: {"customer_id": 2, "name": "Priya Nair", "plan": "Premium"},
    3: {"customer_id": 3, "name": "Karthik R", "plan": "Enterprise"},
}

def init_orders_db():
    conn = sqlite3.connect("orders.db")
    cur = conn.cursor()
    cur.execute("CREATE TABLE IF NOT EXISTS orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER, status TEXT)")
    cur.executemany(
        "INSERT OR REPLACE INTO orders (order_id, customer_id, status) VALUES (?, ?, ?)",
        [
            (1041, 1, "delivered"),
            (1042, 2, "out for delivery"),
            (1043, 3, "processing"),
        ],
    )
    conn.commit()
    conn.close()

def get_customer(customer_id: int) -> dict:
    """Get customer details and subscription plan by customer ID."""
    cid = int(customer_id)
    if cid not in CUSTOMERS_DB:
        return {"error": f"Customer ID {cid} not found"}
    return CUSTOMERS_DB[cid]

def get_order_status(order_id: int) -> dict:
    """Get current delivery status for an order by order ID."""
    oid = int(order_id)
    conn = sqlite3.connect("orders.db")
    cur = conn.cursor()
    cur.execute("SELECT order_id, customer_id, status FROM orders WHERE order_id = ?", (oid,))
    row = cur.fetchone()
    conn.close()
    if not row:
        return {"error": f"Order ID {oid} not found"}
    return {"order_id": row, "customer_id": row[1], "status": row[2]}

TOOL_REGISTRY = {
    "get_customer": get_customer,
    "get_order_status": get_order_status,
}

def execute_tool_safely(name: str, args: dict) -> dict:
    func = TOOL_REGISTRY.get(name)
    if not func:
        return {"error": f"Unknown tool '{name}' requested"}
    try:
        return func(**args)
    except Exception as e:
        return {"error": f"Tool execution failed: {str(e)}"}

def ask_with_tools(question: str):
    config = types.GenerateContentConfig(
        tools=[get_customer, get_order_status],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.0,
    )

    contents = [types.Content(role="user", parts=[types.Part.from_text(text=question)])]
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=contents,
        config=config,
    )

    called_logs = []
    while response.function_calls:
        contents.append(response.candidates[0].content)
        tool_response_parts = []
        for fc in response.function_calls:
            args_str = ", ".join(str(v) for v in fc.args.values())
            called_logs.append(f"Tool: {fc.name}({args_str})")
            result = execute_tool_safely(fc.name, dict(fc.args))
            tool_response_parts.append(
                types.Part.from_function_response(name=fc.name, response=result)
            )
        contents.append(types.Content(role="user", parts=tool_response_parts))
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=contents,
            config=config,
        )

    if called_logs:
        print(" | ".join(called_logs))
    print(f"Answer: {response.text.strip()}")

if __name__ == "__main__":
    init_orders_db()

    print("--- Test 1: Multi-Tool Call ---")
    ask_with_tools("Which plan is customer 2 on and where is order 1042?")
    time.sleep(4.2)

    print("\n--- Test 2: Unknown Customer & Order ID ---")
    ask_with_tools("Check plan for customer 999 and status of order 9999.")
    time.sleep(4.2)

    print("\n--- Test 3: Non-existent Tool Safety Check ---")
    print("Non-existent tool result:", execute_tool_safely("delete_database", {}))
