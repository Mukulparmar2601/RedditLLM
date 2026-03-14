# \# RedditLLM

# 

# A RAG system that pulls answers from Reddit and combines them into a single response using a fine-tuned LLM. You ask a question, it searches Reddit via the Arctic Shift archive, finds the most relevant community answers, and synthesizes them into one coherent reply with source citations.

# 

# \*\*\[Trained LoRA Adapter](https://huggingface.co/Mukul2601/redditllm-mistral-lora)\*\*

# 

# \## What it does

# 

# 1\. You ask a question (anything — tech, finance, cooking, fitness, etc.)

# 2\. The system searches Reddit's full history through Arctic Shift's API

# 3\. Finds relevant posts and comments across multiple subreddits

# 4\. Cleans up the text, chunks it, and indexes it in a vector database

# 5\. Runs hybrid retrieval (semantic search + keyword matching + re-ranking)

# 6\. Feeds the top results to a fine-tuned Mistral-7B which writes a summary

# 7\. Returns the answer with links to the original Reddit threads



\# RedditLLM



A RAG system that pulls answers from Reddit and combines them into a single response using a fine-tuned LLM. You ask a question, it searches Reddit via the Arctic Shift archive, finds the most relevant community answers, and synthesizes them into one coherent reply with source citations.



\*\*\[Trained LoRA Adapter](https://huggingface.co/Mukul2601/redditllm-mistral-lora)\*\*



\## What it does



1\. You ask a question (anything — tech, finance, cooking, fitness, etc.)

2\. The system searches Reddit's full history through Arctic Shift's API

3\. Finds relevant posts and comments across multiple subreddits

4\. Cleans up the text, chunks it, and indexes it in a vector database

5\. Runs hybrid retrieval (semantic search + keyword matching + re-ranking)

6\. Feeds the top results to a fine-tuned Mistral-7B which writes a summary

7\. Returns the answer with links to the original Reddit threads





\## Project structure

redditllm/

├── api/main.py              — FastAPI server (/health, /ask)

├── core/

│   ├── vector\_store.py      — Qdrant wrapper, embedding, indexing

│   ├── retriever.py         — Dense + BM25 + RRF + cross-encoder

│   ├── model\_loader.py      — Mistral + QLoRA loading

│   └── generator.py         — Prompt building, RAG pipeline

├── ingestion/

│   ├── data\_loader.py       — Arctic Shift API, subreddit routing

│   └── preprocessor.py      — Reddit markdown cleanup, chunking

├── training/

│   ├── finetune.py          — QLoRA training pipeline

│   └── TRAINING\_LOG.md      — Loss curve, config, notes

├── evaluation/evaluator.py  — Answer quality metrics

├── tests/test\_preprocessor.py

├── notebooks/demo.ipynb     — Full demo notebook for Kaggle

├── config.py                — All settings via pydantic

├── run.py                   — Entry point (API / Gradio / CLI)

└── requirements.txt



\## Tech used



Python, PyTorch, HuggingFace Transformers, PEFT, Qdrant, Sentence-Transformers, cross-encoder/ms-marco-MiniLM, rank-bm25, FastAPI, Gradio, Arctic Shift API



\## Known issues



\- Arctic Shift needs a subreddit per search, so very niche topics sometimes return thin results

\- BM25 index lives in memory and resets each session

\- Reddit data quality varies — some retrieved answers are tangential despite filtering



\## What I'd improve next



\- Persist the BM25 index alongside Qdrant so repeat queries are instant

\- Add a feedback mechanism (thumbs up/down) to track answer quality over time

\- Try embedding-based subreddit discovery instead of keyword matching

\- Experiment with longer context models to fit more Reddit answers in the prompt

