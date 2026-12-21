import json
from pathlib import Path

from ragevalkit.retrieve import Retriever, load_chunks

KS = (1, 3, 5)
DEPTH = 10


def is_relevant(chunk, q):
    return any(rel["source"] in chunk["source"] and chunk["page"] in rel["pages"]
               for rel in q["relevant"])

def main():
    chunks = load_chunks()
    questions = [json.loads(l) for l in Path("eval/questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    valid = []
    for q in questions:
        n = sum(is_relevant(c, q) for c in chunks)
        if n == 0:
            print(f"WARNING: no chunk matches, skipping: {q['question']}")
        else:
            valid.append(q)
    print(f"{len(valid)} usable questions\n")

    retriever = Retriever(chunks)
    results, per_q = {}, {}
    for mode in Retriever.MODES:
        ranks = []
        for q in valid:
            hits = retriever.search(q["question"], mode=mode, k=DEPTH)
            rank = next((r for r, (i, _) in enumerate(hits, 1) if is_relevant(chunks[i], q)), None)
            ranks.append(rank)
            per_q[mode] = ranks
        row = {f"hit@{k}": round(sum(r is not None and r <= k for r in ranks) / len(ranks), 3) for k in KS}
        row["mrr@10"] = round(sum(1 / r for r in ranks if r) / len(ranks), 3)
        results[mode] = row

        print(f"| Mode | {' | '.join(f'hit@{k}' for k in KS)} | MRR@10 |")
    print("|---|" + "---|" * (len(KS) + 1))
    for mode, row in results.items():
        print(f"| {mode} | " + " | ".join(str(row[f'hit@{k}']) for k in KS) + f" | {row['mrr@10']} |")

    print("\nRank of first relevant chunk per question (None = not in top 10)")
    print("| question | " + " | ".join(Retriever.MODES) + " |")
    for n, q in enumerate(valid):
        print(f"| {q['question'][:60]} | " + " | ".join(str(per_q[m][n]) for m in Retriever.MODES) + " |")

    Path("eval/results.json").write_text(json.dumps({"n_questions": len(valid), "results": results}, indent=2))


if __name__ == "__main__":
    main()