import sys
from ragevalkit.retrieve import load_chunks

term = " ".join(sys.argv[1:]).lower()
found = {}
for c in load_chunks():
    if term in c["text"].lower():
        found.setdefault(c["source"], set()).add(c["page"])
for source, pages in sorted(found.items()):
    print(source, sorted(pages))