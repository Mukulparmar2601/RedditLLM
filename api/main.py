from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from loguru import logger
import sys

from config import settings
from core.vector_store import VectorStore
from core.retriever import HybridRetriever
from core.model_loader import ModelLoader
from core.generator import RAGGenerator
from ingestion.data_loader import RedditDataLoader
from ingestion.preprocessor import TextPreprocessor

logger.remove()
logger.add(sys.stdout, level="INFO")

app_state = {}
all_processed_docs = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting RedditLLM...")
    app_state["data_loader"] = RedditDataLoader()
    app_state["preprocessor"] = TextPreprocessor()
    app_state["vector_store"] = VectorStore(qdrant_url=settings.QDRANT_URL)
    app_state["retriever"] = HybridRetriever(app_state["vector_store"])

    loader = ModelLoader()
    loader.load_base_model(settings.MODEL_NAME)
    loader.attach_lora(lora_path=settings.LORA_PATH)
    app_state["generator"] = RAGGenerator(loader, app_state["retriever"])

    logger.info("Server ready")
    yield
    logger.info("Shutting down")


app = FastAPI(title="RedditLLM", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(default=10, ge=5, le=20)
    temperature: float = Field(default=0.3, ge=0.1, le=1.5)


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": "generator" in app_state}


@app.post("/ask")
async def ask_question(request: AskRequest):
    global all_processed_docs
    try:
        raw = app_state["data_loader"].search_answers(
            request.question, max_answers=200
        )
        if not raw:
            raise HTTPException(status_code=404,
                detail="No Reddit answers found. Try rephrasing.")

        processed = app_state["preprocessor"].process_answers(raw)
        if not processed:
            raise HTTPException(status_code=404,
                detail="No usable answers after processing.")

        app_state["vector_store"].add_documents(processed)
        all_processed_docs.extend(processed)
        app_state["retriever"].update_bm25_index(all_processed_docs)

        result = app_state["generator"].generate(
            request.question,
            top_k=request.top_k,
            temperature=request.temperature
        )

        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "generation_time": result["generation_time"],
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed: {}", str(e))
        raise HTTPException(status_code=500, detail="Internal error.")