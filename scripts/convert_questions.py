import json
from pathlib import Path

from ragevalkit.retrieve import load_chunks

# Questions that were ambiguous or vague get reworded
REWRITE = {
    "What task is the Segment Anything model trained to solve?":
        "In the original Segment Anything paper (SAM, not SAM 2), what task is the model trained to solve?",
    "Which benchmark is used to evaluate PatchCore?":
        "On which main industrial dataset does PatchCore report its headline accuracy?",
}

chunks = load_chunks()
lines = Path("eval/questions_v1_keywords.jsonl").read_text(encoding="utf-8").splitlines()
old = [json.loads(l) for l in lines if l.strip()]

new = []
for q in old:
    pages = sorted({
        c["page"] for c in chunks
        if q["source"] in c["source"]
        and all(k.lower() in c["text"].lower() for k in q["keywords"])
    })
    question = REWRITE.get(q["question"], q["question"])
    new.append({"question": question, "relevant": [{"source": q["source"], "pages": pages}]})
    flag = "   <-- EMPTY" if not pages else ("   <-- TRIM" if len(pages) > 3 else "")
    print(f"{question[:75]}\n    {q['source']} pages {pages}{flag}")

Path("eval/questions.jsonl").write_text(
    "\n".join(json.dumps(n, ensure_ascii=False) for n in new) + "\n", encoding="utf-8")
print(f"\nWrote {len(new)} questions to eval/questions.jsonl")