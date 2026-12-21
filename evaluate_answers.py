import json
import re
import time
from pathlib import Path

from ragevalkit.answer import answer, is_refusal
from ragevalkit.retrieve import Retriever, load_chunks

PAUSE = 4  # seconds between calls, to stay under free-tier rate limits


def read_jsonl(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(l) for l in lines if l.strip()]


def run(questions, retriever, chunks):
    rows = []
    for q in questions:
        reply, sources = answer(q, retriever, chunks)
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", reply)})
        rows.append({
            "question": q,
            "reply": reply,
            "refused": is_refusal(reply),
            "cited": cited,
            "bad_citations": [n for n in cited if not 1 <= n <= len(sources)],
            "sources": [(f"{c['source']} p.{c['page']}", c["text"]) for c in sources],
        })
        print(("REFUSED  " if rows[-1]["refused"] else "ANSWERED ") + q[:70])
        time.sleep(PAUSE)
    return rows


def main():
    chunks = load_chunks()
    retriever = Retriever(chunks)
    in_scope = [q["question"] for q in read_jsonl("eval/questions.jsonl")]
    out_scope = [q["question"] for q in read_jsonl("eval/out_of_scope.jsonl")]

    print("\n== In-scope questions ==")
    ins = run(in_scope, retriever, chunks)
    print("\n== Out-of-scope questions ==")
    outs = run(out_scope, retriever, chunks)

    answered = [r for r in ins if not r["refused"]]
    summary = {
        "in_scope_total": len(ins),
        "in_scope_false_refusals": sum(r["refused"] for r in ins),
        "in_scope_answered_without_citation": sum(1 for r in answered if not r["cited"]),
        "in_scope_answers_with_out_of_range_citation": sum(1 for r in answered if r["bad_citations"]),
        "out_of_scope_total": len(outs),
        "out_of_scope_correct_refusals": sum(r["refused"] for r in outs),
    }
    print("\n" + json.dumps(summary, indent=2))

    Path("eval/answer_results.json").write_text(
        json.dumps({"summary": summary, "in_scope": ins, "out_of_scope": outs},
                   indent=2, ensure_ascii=False), encoding="utf-8")

    # Review file: read each answer next to its passages and judge support by hand
    lines = ["# Citation support review", "",
             "For each claim, open the cited passage and mark SUPPORTED / NOT SUPPORTED.", ""]
    for r in ins + outs:
        if r["refused"]:
            continue
        lines += [f"## {r['question']}", "", r["reply"], ""]
        for n, (label, text) in enumerate(r["sources"], 1):
            lines.append(f"**[{n}] {label}**: {text[:700]}\n")
    Path("eval/answer_review.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote eval/answer_results.json and eval/answer_review.md")


if __name__ == "__main__":
    main()