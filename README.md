# RedditLLM

A RAG system that pulls answers from Reddit and combines them into a single response using a fine-tuned LLM. You ask a question, it searches Reddit via the Arctic Shift archive, finds the most relevant community answers, and synthesizes them into one coherent reply with source citations.

[Trained LoRA Adapter](https://huggingface.co/Mukul2601/redditllm-mistral-lora) | 
[Live Demo](https://huggingface.co/spaces/Mukul2601/redditllm)

> The live demo runs on HuggingFace's free CPU tier using base Mistral without the LoRA adapter, so responses are slower and less refined than the full GPU version. For the best results, run the Kaggle notebook with the trained LoRA loaded.

## What it does

You ask a question on any topic. The system searches Reddit's full history through the Arctic Shift API, pulls relevant posts and comments from multiple subreddits, cleans and indexes them in a vector database, runs hybrid retrieval to find the best matches, and feeds them to a fine-tuned Mistral-7B that writes a synthesized answer citing the original subreddits.

```
Question → Arctic Shift API → Clean and Chunk → Qdrant Vector DB
  → Dense Search + BM25 + Reciprocal Rank Fusion
  → Cross-Encoder Re-ranking → Top 10 contexts
  → Mistral-7B with LoRA → Synthesized Answer
```

## How to run

You need a GPU for model inference. Easiest way is Colab or Kaggle with a free T4.

```bash
git clone https://github.com/Mukul2601/redditllm.git
cd redditllm
pip install -r requirements.txt
```

```bash
python run.py                                      # starts FastAPI server on port 8000
python run.py --gradio                             # launches Gradio web UI
python run.py --ask "best way to learn Python?"    # single question from terminal
```

Or open the notebook in `notebooks/demo.ipynb` on Kaggle with a GPU runtime.

## How retrieval works

Started with pure semantic search and the results were decent but missed exact technical terms. Adding BM25 keyword search helped — queries like "Python GIL" now correctly match documents containing "GIL" instead of returning vaguely related concurrency content.

The two result lists get merged using Reciprocal Rank Fusion which works on ranks instead of raw scores, so different scoring scales don't cause problems. Then a cross-encoder re-ranks the top 30 candidates down to 10. The cross-encoder sees query and document together, catching relevance that separate encoders miss.

Arctic Shift's API requires a subreddit for every search, so I built a routing system that picks relevant subreddits per question. A finance question goes to r/personalfinance and r/investing. A Linux question goes to r/linux and r/linux4noobs. General subreddits like r/explainlikeimfive and r/NoStupidQuestions act as fallbacks for topics that don't match any category. There's also dynamic subreddit discovery via the Arctic Shift subreddit search endpoint for niche topics.

## Fine-tuning

Base Mistral-7B-Instruct follows instructions well out of the box, but it doesn't cite subreddits or handle conflicting Reddit opinions the way I wanted. The LoRA adapter teaches it that specific synthesis style.

| | |
|---|---|
| Base model | Mistral-7B-Instruct-v0.3 |
| Method | QLoRA — 4-bit NF4 quantization with LoRA rank 16 |
| Data | Around 1050 examples — 10 hand-crafted templates repeated 5x plus 800 from ELI5 |
| Training | 500 steps with cosine schedule, took about 40 minutes on Kaggle T4 x2 |
| Loss | Started at 0.71, ended at 0.32 |
| Adapter size | About 20MB |

Starting loss was low because Mistral-Instruct already knows how to follow instructions. The LoRA is just learning the Reddit-specific synthesis pattern — citing subreddits, presenting multiple viewpoints, writing in prose paragraphs instead of bullet points.

Full training config and loss curve in [training/TRAINING_LOG.md](training/TRAINING_LOG.md).

## Evaluation

Tested on 8 questions across different topics.

| Metric | Value |
|---|---|
| Avg answer length | Around 150 words |
| Avg generation time | 3-4 seconds on T4 |
| Empty answer rate | Under 5 percent |
| Unique subreddits per answer | 4 or more |

Technical questions consistently produced longer and more detailed answers than lifestyle topics, likely because Reddit's programming communities tend to write more thorough responses.

## Project structure

```
redditllm/
├── api/main.py              — FastAPI endpoints
├── core/
│   ├── vector_store.py      — Qdrant wrapper and embedding
│   ├── retriever.py         — Hybrid search with re-ranking
│   ├── model_loader.py      — Mistral loading with QLoRA
│   └── generator.py         — RAG prompt building and generation
├── ingestion/
│   ├── data_loader.py       — Arctic Shift client with subreddit routing
│   └── preprocessor.py      — Reddit text cleanup and chunking
├── training/
│   ├── finetune.py          — QLoRA training pipeline
│   └── TRAINING_LOG.md      — Training config and results
├── evaluation/evaluator.py  — Quality metrics
├── tests/test_preprocessor.py
├── notebooks/demo.ipynb     — Kaggle demo notebook
├── config.py
├── run.py                   — CLI entry point
└── requirements.txt
```

## Tech

Python, PyTorch, Transformers, PEFT, Qdrant, Sentence-Transformers, cross-encoder/ms-marco-MiniLM, rank-bm25, FastAPI, Gradio, Arctic Shift API

## Known issues and next steps

Arctic Shift needs one subreddit per API call, so niche topics with no matching category can return thin results. The BM25 index is in-memory and resets each session. Reddit data quality varies and some retrieved answers end up tangential despite filtering.

Things I want to add: persisting the BM25 index alongside Qdrant for faster repeat queries, a thumbs up/down feedback loop to track answer quality, embedding-based subreddit discovery instead of keyword matching, and support for longer context windows to fit more Reddit answers in the prompt.
