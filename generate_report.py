import json
from collections import Counter

def format_citations(citations):
    if not citations:
        return "-"
    return "; ".join(f"{c['source']}, Page {c['page']}" for c in citations)

def is_faithful(answer, citations, grounded, refusal):
    # Faithful if answer is grounded and not a refusal
    return grounded and not refusal

def is_hallucinated(answer, citations, grounded, refusal):
    # Hallucinated if not grounded and not a refusal
    return not grounded and not refusal

def main():
    with open("evaluation_results.json", "r", encoding="utf-8") as f:
        results = json.load(f)

    total = len(results)
    retrieval_hits = 0
    faithful = 0
    hallucinated = 0
    answer_scores = []

    for r in results:
        answer = r.get("answer", "")
        citations = r.get("citations", [])
        grounded = r.get("grounded", False)
        refusal = r.get("refusal_reason", "")
        # Retrieval hit: at least one citation
        if citations:
            retrieval_hits += 1
        # Faithfulness: answer is grounded and not a refusal
        if is_faithful(answer, citations, grounded, refusal):
            faithful += 1
        # Hallucination: answer is not grounded and not a refusal
        if is_hallucinated(answer, citations, grounded, refusal):
            hallucinated += 1
        # For qualitative analysis, score: 2=faithful, 1=partial, 0=hallucinated/refusal
        if grounded and not refusal:
            score = 2
        elif citations and not refusal:
            score = 1
        else:
            score = 0
        answer_scores.append((score, r))

    # Sort for best/worst answers
    best = sorted(answer_scores, key=lambda x: -x[0])[:5]
    worst = sorted(answer_scores, key=lambda x: x[0])[:5]

    with open("report.md", "w", encoding="utf-8") as f:
        f.write("# RAG Chatbot Evaluation Report\n\n")
        f.write("**Date:** March 30, 2026\n\n")
        f.write(f"**Retrieval hit-rate:** {retrieval_hits}/{total} ({retrieval_hits/total:.1%})\n")
        f.write(f"**Faithfulness:** {faithful}/{total} ({faithful/total:.1%})\n")
        f.write(f"**Hallucination rate:** {hallucinated}/{total} ({hallucinated/total:.1%})\n\n")
        f.write("---\n\n")
        f.write("## Evaluation Results\n\n")
        f.write("| # | Question | Answer | Grounded | Citations |\n")
        f.write("|---|----------|--------|----------|-----------|\n")
        for idx, r in enumerate(results, 1):
            answer = r.get("answer", "-").replace("\n", " ").replace("|", " ")
            grounded = str(r.get("grounded", False))
            citations = format_citations(r.get("citations", []))
            question = r.get("question", "-").replace("|", " ")
            f.write(f"| {idx} | {question} | {answer} | {grounded} | {citations} |\n")
        f.write("\n---\n\n")
        f.write("## Qualitative Analysis\n\n")
        f.write("### 5 Best Answers\n")
        for score, r in best:
            f.write(f"- **Q:** {r['question']}\n  - **A:** {r['answer']}\n  - **Grounded:** {r['grounded']}\n  - **Citations:** {format_citations(r.get('citations', []))}\n  - **Explanation:** Faithful, well-cited answer.\n\n")
        f.write("### 5 Worst Answers\n")
        for score, r in worst:
            f.write(f"- **Q:** {r['question']}\n  - **A:** {r['answer']}\n  - **Grounded:** {r['grounded']}\n  - **Citations:** {format_citations(r.get('citations', []))}\n  - **Explanation:** Likely hallucinated or unsupported.\n\n")
    print("Full markdown report with metrics and qualitative analysis generated as report.md.")

if __name__ == "__main__":
    main()
