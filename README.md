# ragevalkit

![ragevalkit demo](assets/ragdemo.png)

A small RAG retrieval toolkit with evaluation built in. It ingests your PDFs, searches them four ways (BM25, dense embeddings, hybrid fusion, hybrid + cross-encoder reranker), and measures how well each method finds the right passage on your own documents.

**Status:** ingestion, retrieval, cited answers, a Gradio demo and both retrieval and answer evaluation work.

## What it does

1. **Ingest** PDF / txt / md files into overlapping ~200-word chunks that keep the source file and page number.
2. **Retrieve** with four modes:
   - `bm25`: keyword ranking ([rank-bm25](https://github.com/dorianbrown/rank_bm25))
   - `dense`: cosine similarity over `all-MiniLM-L6-v2` embeddings
   - `hybrid`: BM25 + dense merged with reciprocal rank fusion
   - `hybrid+rerank`: top-30 hybrid candidates re-scored by the `ms-marco-MiniLM-L-6-v2` cross-encoder
3. **Evaluate** each mode on a labelled question set: hit@1/3/5 and MRR@10, plus a per-question rank table.
4. **Answer** with an LLM using the top retrieved passages. Answers carry numbered citations to the source file and page, and the model is told to reply "I can't find this in the provided documents." when the sources don't cover the question. Backends: Gemini, Anthropic or a local Ollama model.
5. **Demo** (`python app.py`): ask a question, see the cited answer next to the retrieved passages, and switch retrieval mode.
6. **Evaluate answers** (`python evaluate_answers.py`): refusal on out-of-scope questions, false refusals, and citation checks.

## Quick start

Requires Python 3.10 and PyTorch (GPU optional).

```bash
git clone https://github.com/arin-damle/ragevalkit.git
cd ragevalkit
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

python scripts/download_demo_corpus.py     # 7 arXiv papers (not stored in this repo)
python -m ragevalkit.ingest data/papers    # writes indexes/chunks.jsonl
python scripts/try_search.py "How does PatchCore reduce the size of its memory bank?"
python evaluate.py                         # retrieval evaluation table
```

### Cited answers

Pick a backend with environment variables (PowerShell shown; never commit keys):

```powershell
# Gemini (free-tier key from Google AI Studio works)
$env:RAGEVALKIT_LLM = "gemini"
$env:GEMINI_API_KEY = "<your key>"
$env:RAGEVALKIT_MODEL = "model-id-1,model-id-2"   # tried in order if one is busy

# or a local model: install Ollama, `ollama pull qwen2.5:3b`, then
$env:RAGEVALKIT_LLM = "ollama"

python -m ragevalkit.answer "How does PatchCore reduce the size of its memory bank?"
```

With the same variables set:

```bash
python app.py                # local demo: cited answer next to the retrieved passages
python evaluate_answers.py   # refusal and citation checks (about 22 model calls)
```

## How the evaluation works

- **Corpus:** 7 arXiv papers (PatchCore, SAM, SAM 2, LoRA, PaDiM, RAG, DPR), 652 chunks.
- **Questions:** 12 hand-written questions in `eval/questions.jsonl`, each labelled with the paper and the pages that state or explain the answer.
- **Relevance:** a retrieved chunk counts as relevant if it comes from a labelled page of the right paper.
- **Metrics:** hit@k (a relevant chunk appears in the top k) and MRR@10.

The first version of the question set used keyword matching to decide relevance. I replaced it with page-level labels because keyword matching favoured word-matching methods (see `eval/questions_v1_keywords.jsonl` and `eval/results_v1_strict.json`). One page label (the PatchCore headline-dataset question) was corrected after inspecting the retrieved chunks, because two pages that clearly state the answer had been left out. The other labels were not changed after seeing results.

## Results

12 questions, 4 retrieval modes.

| Mode | hit@1 | hit@3 | hit@5 | MRR@10 |
|---|---|---|---|---|
| bm25 | 0.417 | 0.75 | 0.833 | 0.59 |
| dense | 0.583 | 0.667 | 0.917 | 0.675 |
| hybrid | 0.417 | 0.833 | 0.833 | 0.649 |
| hybrid+rerank | 0.333 | 0.917 | 0.917 | 0.611 |

### What the results do and don't show

- With 12 questions, one question moves hit@k by 0.083. The differences between modes are within noise, so **no method is declared best**.
- Dense retrieval has the best hit@1 and MRR@10. The reranker has the best hit@3 and hit@5 but the lowest hit@1: it usually finds a relevant chunk in the top 3 but doesn't always rank it first.
- Fusion helped where one retriever failed: for the SA-1B dataset question BM25 ranked the answer 10th and dense search missed it, while hybrid found it at rank 2 and the reranker at rank 1.
- **Negation fails.** "In the original Segment Anything paper (SAM, not SAM 2)…" returned only SAM 2 chunks in the reranked top 3, because the retrievers treat the negated term as a match.
- One label (the PatchCore headline-dataset question) was corrected after inspecting the retrieved chunks, because two pages that clearly state the answer had been left out. The correction raised dense, hybrid and rerank scores and left BM25 unchanged. The uncorrected run is saved in `eval/results_v1_strict.json`.

## Answer evaluation

Answers use the top 5 passages from `hybrid+rerank`, generated by Gemini (`gemini-3.1-flash-lite`, falling back to `gemini-2.5-flash` and `gemini-2.5-flash-lite` when a model is busy).

| Check | Result |
|---|---|
| Out-of-scope questions correctly refused | 10 / 10 |
| In-scope questions wrongly refused | 1 / 12 |
| Answers with no citation | 0 / 11 |
| Answers citing a non-existent source number | 0 / 11 |

Small test: 12 in-scope questions (the retrieval set) and 10 out-of-scope questions, all written by one person. Five of the out-of-scope questions are unrelated to the papers, so the refusal result is optimistic. Citations are only checked for format (every non-refused answer has at least one citation, and each number points to a retrieved passage). Whether a cited passage actually supports the claim has not been measured.

The one false refusal (the LoRA parameter-reduction question) was a retrieval miss, not a generation error: the chunk containing the answer sentence was not in the top 5, and the page-1 chunk that was retrieved did not contain it, so the model refused correctly given its context. This also shows a weakness of page-level relevance labels, which count any chunk on a labelled page as a hit.

## Limitations

- Small question set (12), written by one person; labels are my judgement of which pages state the answer.
- Page-level labels are lenient in one direction (any chunk on a labelled page counts) and strict in another (answers on unlabelled pages count as misses).
- Chunks never cross page boundaries, so a sentence split across two pages is cut.
- One small corpus of ML papers; results may not transfer to other document types.
- Retrieval only. No answer generation or answer-quality evaluation yet.
- Answer generation has not been evaluated yet: citations are not automatically verified, and the "refuse when unsure" behaviour has only been spot-checked.
- Citation support (does the cited passage back up the claim?) is not evaluated; I spot-checked a few answers by hand.

## Roadmap

- [x] Cited answer generation that refuses when the sources don't cover the question
- [x] Gradio demo
- [ ] Answer-level checks: refusal rate on out-of-scope questions, citation validity
- [ ] Grow the question set to ~40 hand-written questions plus a larger LLM-generated set
- [ ] Per-category breakdown (keyword-like vs paraphrased vs negated questions)
- [ ] Measure citation support (manual review or an LLM judge)

## Data and licenses

The papers are downloaded from arXiv by `scripts/download_demo_corpus.py` and are not included in this repo; each paper keeps its own license. Code is released under the MIT license.