import argparse
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

import fitz  # PyMuPDF


@dataclass
class Chunk:
    chunk_id: str
    source: str
    page: int
    text: str


def read_pages(path: Path):
    """Yield (page_number, raw_text) for a PDF, .txt or .md file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        with fitz.open(path) as doc:
            for i, page in enumerate(doc, start=1):
                yield i, page.get_text()
    elif suffix in {".txt", ".md"}:
        yield 1, path.read_text(encoding="utf-8", errors="ignore")


def clean(text: str) -> str:
    text = re.sub(r"-\n(\w)", r"\1", text)      # re-join words hyphenated across lines
    text = re.sub(r"\s*\n\s*", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def chunk_words(text: str, size: int = 200, overlap: int = 40):
    """Split text into overlapping word windows."""
    words = text.split()
    step = size - overlap
    for start in range(0, max(len(words), 1), step):
        piece = words[start:start + size]
        if start > 0 and len(piece) < 30:        # tail already covered by the overlap
            break
        if piece:
            yield " ".join(piece)
        if start + size >= len(words):
            break


def ingest_folder(folder, size: int = 200, overlap: int = 40):
    chunks = []
    for path in sorted(Path(folder).rglob("*")):
        if path.suffix.lower() not in {".pdf", ".txt", ".md"}:
            continue
        for page_no, raw in read_pages(path):
            for j, piece in enumerate(chunk_words(clean(raw), size, overlap)):
                chunks.append(Chunk(f"{path.stem}:p{page_no}:c{j}", path.name, page_no, piece))
    return chunks


def save_chunks(chunks, out_path):
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default="indexes/chunks.jsonl")
    ap.add_argument("--size", type=int, default=200)
    ap.add_argument("--overlap", type=int, default=40)
    args = ap.parse_args()

    chunks = ingest_folder(args.folder, args.size, args.overlap)
    save_chunks(chunks, args.out)
    docs = len({c.source for c in chunks})
    avg = sum(len(c.text.split()) for c in chunks) / max(len(chunks), 1)
    print(f"{docs} documents -> {len(chunks)} chunks (avg {avg:.0f} words) saved to {args.out}")