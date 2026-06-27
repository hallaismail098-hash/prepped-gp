"""
export_questions.py
Pull the unique interview questions out of RecruitView's metadata into a small
questions.json the backend can serve to users — no need to keep the full dataset
around just to ask a question.

Run once:  python export_questions.py
"""
import json
import os

DATASET = os.path.expanduser("~/datasets/recruitview/metadata.jsonl")

seen = {}
with open(DATASET) as f:
    for line in f:
        e = json.loads(line)
        qid, q = e.get("question_id"), e.get("question")
        if qid is not None and q and qid not in seen:
            seen[qid] = q.strip()

questions = [{"id": qid, "question": q} for qid, q in sorted(seen.items())]
json.dump(questions, open("questions.json", "w"), indent=2)

print(f"Exported {len(questions)} unique questions to questions.json\n")
for item in questions:
    print(f"  [{item['id']}] {item['question']}")
