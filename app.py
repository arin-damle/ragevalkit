import gradio as gr

from ragevalkit.answer import answer, is_refusal
from ragevalkit.retrieve import Retriever, load_chunks

chunks = load_chunks()
retriever = Retriever(chunks)

EXAMPLES = [
    "How does PatchCore reduce the size of its memory bank?",
    "How should the rank of the low-rank update be chosen in LoRA?",
    "What is the name of the mask dataset released with Segment Anything?",
    "How does DPR choose negative passages for training?",
    "What is the capital of France?",
]


def ask(question, mode):
    question = (question or "").strip()
    if not question:
        return "Type a question first.", ""
    try:
        reply, sources = answer(question, retriever, chunks, mode=mode)
    except Exception as e:
        print("LLM error:", repr(e))
        return "The language model is unavailable right now. Please try again in a minute.", ""

    heading = ("**Closest passages found (the model did not use them: they don't answer the question)**"
               if is_refusal(reply) else "**Retrieved passages**")
    passages = "\n\n".join(
        f"**[{n}] {c['source']}, page {c['page']}**\n\n> {c['text'][:600]}..."
        for n, c in enumerate(sources, 1)
    )
    return reply, f"{heading}\n\n{passages}"


with gr.Blocks(title="ragevalkit demo") as demo:
    gr.Markdown(
        "# ragevalkit demo\n"
        "Ask a question about 7 arXiv papers (PatchCore, SAM, SAM 2, LoRA, PaDiM, RAG, DPR). "
        "Answers cite the source passages; if the papers don't cover the question, it says so."
    )
    question = gr.Textbox(label="Question", lines=2)
    mode = gr.Dropdown(Retriever.MODES, value="hybrid+rerank", label="Retrieval mode")
    button = gr.Button("Ask", variant="primary")
    reply = gr.Markdown(label="Answer")
    passages = gr.Markdown()
    gr.Examples(EXAMPLES, inputs=[question])
    button.click(ask, [question, mode], [reply, passages])
    question.submit(ask, [question, mode], [reply, passages])

if __name__ == "__main__":
    demo.launch()