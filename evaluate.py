import json
import requests
from config import settings
from pathlib import Path

def load_questions():
    with open("questions.json", "r", encoding="utf-8") as f:
        return json.load(f)

def evaluate():
    questions = load_questions()
    results = []
    api_url = "http://127.0.0.1:8000/query"
    for q in questions:
        try:
            response = requests.post(api_url, json={"query": q["question"]})
            result = response.json()
        except Exception as e:
            result = {"answer": None, "citations": [], "refusal_reason": str(e), "grounded": False}
        results.append({
            "question": q["question"],
            "expected": q.get("expected"),
            "answer": result.get("answer"),
            "citations": result.get("citations"),
            "refusal_reason": result.get("refusal_reason"),
            "grounded": result.get("grounded")
        })
    with open("evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Evaluation complete. Results saved to evaluation_results.json.")

if __name__ == "__main__":
    evaluate()
