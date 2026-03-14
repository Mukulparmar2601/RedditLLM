import argparse
import uvicorn


def run_api():
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)


def run_gradio():
    import gradio as gr
    from config import settings
    from core.vector_store import VectorStore
    from core.retriever import HybridRetriever
    from core.model_loader import ModelLoader
    from core.generator import RAGGenerator
    from ingestion.data_loader import RedditDataLoader
    from ingestion.preprocessor import TextPreprocessor

    data_loader = RedditDataLoader()
    preprocessor = TextPreprocessor()
    vector_store = VectorStore(qdrant_url=settings.QDRANT_URL)
    retriever = HybridRetriever(vector_store)

    loader = ModelLoader()
    loader.load_base_model(settings.MODEL_NAME)
    loader.attach_lora(lora_path=settings.LORA_PATH)

    generator = RAGGenerator(loader, retriever)
    all_docs = []

    def ask(question):
        nonlocal all_docs
        if not question.strip():
            return "Please enter a question.", ""

        raw = data_loader.search_answers(question, max_answers=200)
        if not raw:
            return "No Reddit answers found. Try rephrasing.", ""

        processed = preprocessor.process_answers(raw)
        if not processed:
            return "No usable answers.", ""

        vector_store.add_documents(processed)
        all_docs.extend(processed)
        retriever.update_bm25_index(all_docs)

        result = generator.generate(question, temperature=0.3)

        sources = "\n".join([
            f"r/{s['subreddit']} ({s['score']} upvotes) — {s['post_title'][:60]}"
            for s in result['sources'][:7]
        ])
        stats = f"{len(raw)} answers found | {len(processed)} chunks | {result['generation_time']:.1f}s"

        return result['answer'], f"{stats}\n\n{sources}"

    with gr.Blocks(title="RedditLLM") as demo:
        gr.Markdown("# RedditLLM")
        gr.Markdown("Ask anything — searches Reddit and synthesizes an answer using AI.")
        question = gr.Textbox(label="Question", lines=2,
                              placeholder="e.g. What's the best way to learn Python?")
        btn = gr.Button("Ask", variant="primary")
        answer = gr.Textbox(label="Answer", lines=15)
        sources = gr.Textbox(label="Sources", lines=8)
        btn.click(fn=ask, inputs=[question], outputs=[answer, sources])
        question.submit(fn=ask, inputs=[question], outputs=[answer, sources])
    demo.launch(share=True)


def run_cli(question):
    from config import settings
    from core.vector_store import VectorStore
    from core.retriever import HybridRetriever
    from core.model_loader import ModelLoader
    from core.generator import RAGGenerator
    from ingestion.data_loader import RedditDataLoader
    from ingestion.preprocessor import TextPreprocessor

    data_loader = RedditDataLoader()
    preprocessor = TextPreprocessor()
    vector_store = VectorStore(qdrant_url=settings.QDRANT_URL)
    retriever = HybridRetriever(vector_store)

    loader = ModelLoader()
    loader.load_base_model(settings.MODEL_NAME)
    loader.attach_lora(lora_path=settings.LORA_PATH)

    generator = RAGGenerator(loader, retriever)

    raw = data_loader.search_answers(question, max_answers=200)
    processed = preprocessor.process_answers(raw)
    vector_store.add_documents(processed)
    retriever.update_bm25_index(processed)

    result = generator.generate(question, temperature=0.3)

    print(f"\n{result['answer']}")
    print(f"\n--- {len(result['sources'])} sources | {result['generation_time']:.1f}s ---")
    for s in result['sources'][:5]:
        print(f"  r/{s['subreddit']} ({s['score']} upvotes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RedditLLM")
    parser.add_argument("--gradio", action="store_true", help="Launch Gradio UI")
    parser.add_argument("--ask", type=str, help="Ask a single question")
    args = parser.parse_args()

    if args.gradio:
        run_gradio()
    elif args.ask:
        run_cli(args.ask)
    else:
        run_api()