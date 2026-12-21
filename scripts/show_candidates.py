import json
import sys
from pathlib import Path

from ragevalkit.retrieve import load_chunks

lines = Path("eval/questions_v1_keywords.jsonl").read_text(encoding="utf-8").splitlines()
old = [json.loads(l) for l in lines if l.strip()]
n = int(sys.argv[1])
q = old[n - 1]
print(f"Q{n}: {q['question']}   keywords={q['keywords']}\n")

for c in load_chunks():
    text, low = c["text"], c["text"].lower()
    if q["source"] in c["source"] and all(k.lower() in low for k in q["keywords"]):
        pos = low.find(q["keywords"][0].lower())
        print(f"--- page {c['page']}: ...{text[max(0, pos - 150):pos + 250]}...\n")