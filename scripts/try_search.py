import sys
from ragevalkit.retrieve import Retriever, load_chunks

query = " ".join(sys.argv[1:]) or "How does PatchCore reduce the size of its memory bank?"
chunks = load_chunks()
retriever = Retriever(chunks)

for mode in Retriever.MODES:
    print(f"\n=== {mode} ===")
    for idx, score in retriever.search(query, mode=mode, k=3):
        c = chunks[idx]
        print(f"[{score:.3f}] {c['source']} p.{c['page']}: {c['text'][:140]}...")