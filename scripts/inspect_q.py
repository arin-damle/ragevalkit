import json
import sys
from pathlib import Path

from evaluate import is_relevant
from ragevalkit.retrieve import Retriever, load_chunks

n = int(sys.argv[1])
mode = sys.argv[2] if len(sys.argv) > 2 else "hybrid+rerank"

lines = Path("eval/questions.jsonl").read_text(encoding="utf-8").splitlines()
questions = [json.loads(l) for l in lines if l.strip()]
q = questions[n - 1]
chunks = load_chunks()
print("Q:", q["question"], "| relevant:", q["relevant"])
for rank, (i, score) in enumerate(Retriever(chunks).search(q["question"], mode=mode, k=3), 1):
    c = chunks[i]
    print(f"\n#{rank} relevant={is_relevant(c, q)} {c['source']} p.{c['page']}\n{c['text'][:450]}")