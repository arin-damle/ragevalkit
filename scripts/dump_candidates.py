import json
import re
from pathlib import Path

from ragevalkit.retrieve import load_chunks


def looks_like_references(text):
    return len(re.findall(r"\[\d+\]\s+[A-Z]", text)) >= 3


chunks = [c for c in load_chunks() if not looks_like_references(c["text"])]
lines = Path("eval/questions_v1_keywords.jsonl").read_text(encoding="utf-8").splitlines()
old = [json.loads(l) for l in lines if l.strip()]

out = []
for n, q in enumerate(old, 1):
    out.append(f"\n===== Q{n}: {q['question']}  keywords={q['keywords']} =====")
    seen = set()
    for c in chunks:
        low = c["text"].lower()
        if (q["source"] in c["source"] and c["page"] not in seen
                and all(k.lower() in low for k in q["keywords"])):
            seen.add(c["page"])
            pos = low.find(q["keywords"][0].lower())
            out.append(f"--- page {c['page']}: ...{c['text'][max(0, pos - 150):pos + 250]}...")
    print(f"Q{n}: {len(seen)} candidate pages {sorted(seen)}")

Path("candidates.txt").write_text("\n".join(out), encoding="utf-8")
print("Wrote candidates.txt")