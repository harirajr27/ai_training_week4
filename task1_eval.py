import os
import json
import time
from pathlib import Path
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def run_eval(version: str):
    prompt_path = Path(f"prompts/classifier_{version}.txt")
    template = prompt_path.read_text(encoding="utf-8")

    with open("golden.jsonl", "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]

    correct = 0
    total = len(dataset)

    for item in dataset:
        prompt = template.format(ticket=item["ticket"])
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0),
        )
        predicted = response.text.strip().strip(".")
        if predicted.lower() == item["category"].lower():
            correct += 1
        time.sleep(4.2)

    pct = int((correct / total) * 100)
    print(f"{version}: {correct}/{total} ({pct}%)", flush=True)
    return correct, total, pct

if __name__ == "__main__":
    c1, t1, p1 = run_eval("v1")
    c2, t2, p2 = run_eval("v2")
    print(f"Improvement: +{p2 - p1}% ({c1}/{t1} -> {c2}/{t2})")
