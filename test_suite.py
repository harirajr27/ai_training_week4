import time
from fastapi.testclient import TestClient
from task4_rag_api import app

client = TestClient(app)

def test_1_classifier_valid_category():
    res = client.post("/classify", json={"ticket": "I was double charged on my invoice this month."})
    assert res.status_code == 200
    data = res.json()
    assert data["category"] in ["Billing", "Technical", "Account"]
    time.sleep(4.2)

def test_2_extractor_valid_ticket_info():
    res = client.post("/classify", json={"ticket": "Hi, I am Rahul. CloudSync crashes with error 500!"})
    assert res.status_code == 200
    extracted = res.json()["extracted"]
    assert extracted["customer_name"]
    assert extracted["issue_type"] in ["Billing", "Technical", "Account"]
    assert 1 <= extracted["urgency"] <= 5
    time.sleep(4.2)

def test_3_tool_calling_invoked():
    res = client.post("/chat", json={"session_id": "test_sess", "message": "Which plan is customer 2 on and where is order 1042?"})
    assert res.status_code == 200
    data = res.json()
    assert "get_customer" in data["tools_used"]
    assert "get_order_status" in data["tools_used"]
    assert "premium" in data["reply"].lower()
    time.sleep(4.2)

def test_4_rag_in_manual_with_sources():
    res = client.post("/ask", json={"question": "How are files encrypted in CloudSync?"})
    assert res.status_code == 200
    data = res.json()
    assert "aes-256" in data["answer"].lower()
    assert len(data["sources"]) > 0
    assert "page" in data["sources"][0]
    time.sleep(4.2)

def test_5_rag_out_of_manual_refusal():
    res = client.post("/ask", json={"question": "What is the price of an iPhone 16 Pro?"})
    assert res.status_code == 200
    data = res.json()
    assert data["answer"] == "I don't know based on the provided manual."
    assert data["sources"] == []
