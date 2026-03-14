from typing import List, Dict, Optional
from loguru import logger
import time


class RAGGenerator:
    """Generates answers by combining retrieved Reddit context with Phi-2."""

    def __init__(self, model_loader, retriever):
        """
        Args:
            model_loader: ModelLoader instance (CHUNK 8)
            retriever: HybridRetriever instance (CHUNK 7)
        """
        self.model_loader = model_loader
        self.retriever = retriever

    def build_prompt(self, question: str, contexts: List[Dict]) -> str:
        """
        Build the prompt Phi-2 will see.

        PROMPT ENGINEERING — Design decisions:

        1. System instruction at top: Tells model its role explicitly.
           Phi-2 responds well to clear instructions.

        2. Context ordering: HIGHEST scoring answers first.
           LLMs have "primacy bias" — more attention to beginning content.

        3. Metadata in context: Including subreddit, upvotes, similarity.
           Helps model judge quality: "r/askscience with 200 upvotes
           is more trustworthy than r/askreddit with 5 upvotes."

        4. Explicit conflict instructions: Without this, model picks one
           side. We want it to present both perspectives.

        5. Token budget: Each answer truncated to 400 chars. With 10
           answers × 400 chars + prompt + response ≈ 1500 tokens.
           Leaves room for generation within Phi-2's 2048 context window.
        """
        context_parts = []
        for i, ctx in enumerate(contexts, 1):
            meta = ctx.get('metadata', {})
            subreddit = meta.get('subreddit', 'unknown')
            score = meta.get('score', 0)
            is_code = meta.get('is_code', False)

            answer_type = "Code" if is_code else "Answer"
            context_parts.append(
                f"[{answer_type} {i}] (r/{subreddit}, {score} upvotes):\n"
                f"{ctx['text'][:400]}"
            )

        context_text = "\n\n".join(context_parts)

        prompt = f"""### Instruction:
You are RedditLLM, an AI that synthesizes Reddit community answers into clear, helpful responses.
Given the Reddit answers below, create a comprehensive response that:
1. Combines the best insights from multiple answers
2. Mentions which subreddits provided useful perspectives (e.g., "According to r/askscience...")
3. If answers conflict, presents both viewpoints fairly
4. Uses a conversational but informative tone
5. If code examples are provided, include them with explanations
6. Write at least 3-4 paragraphs.
7. Write in plain paragraphs only.
8.Ignore any answers that are not directly relevant to the question.

### Context (Reddit Community Answers):
{context_text}

### Question:
{question}

### Response:"""

        return prompt

    def generate(
        self, question: str, top_k: int = 10,
        min_score: Optional[int] = None,
        max_new_tokens: int = 1024, temperature: float = 0.7
    ) -> Dict:
        """
        Full RAG pipeline: retrieve → build prompt → generate.

        This is the main entry point called by the API.

        Args:
            question: User's question
            top_k: Number of Reddit answers to include as context
            min_score: Minimum upvote threshold for retrieved answers
            max_new_tokens: Max length of generated response
            temperature: Creativity (0=factual, 1=creative)

        Returns:
            Dict with: answer, sources, retrieval_scores,
                       prompt_tokens, generation_time
        """
        start_time = time.time()

        # Step 1: Retrieve relevant Reddit answers
        logger.info("Generating answer for: '{}'", question[:80])
        contexts = self.retriever.retrieve(
            query=question,
            top_k_final=top_k,
            min_score=min_score
        )

        if not contexts:
            return {
                "answer": "I couldn't find relevant Reddit answers for your question. "
                         "Try rephrasing or asking about a more common topic.",
                "sources": [],
                "retrieval_scores": [],
                "prompt_tokens": 0,
                "generation_time": 0
            }

        # Step 2: Build prompt with context
        prompt = self.build_prompt(question, contexts)
        prompt_tokens = len(self.model_loader.tokenizer.encode(prompt))
        logger.debug("Prompt: {} tokens ({} context docs)", prompt_tokens, len(contexts))

        # Step 3: Generate response
        answer = self.model_loader.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature
        )

        generation_time = time.time() - start_time

        # Step 4: Format sources for citation
        sources = []
        for ctx in contexts:
            meta = ctx.get('metadata', {})
            sources.append({
                "url": meta.get('source_url', ''),
                "subreddit": meta.get('subreddit', ''),
                "score": meta.get('score', 0),
                "post_title": meta.get('post_title', ''),
                "relevance": round(ctx.get('rerank_score', 0), 4)
            })

        result = {
            "answer": answer,
            "sources": sources,
            "retrieval_scores": [
                round(ctx.get('rerank_score', 0), 4) for ctx in contexts
            ],
            "prompt_tokens": prompt_tokens,
            "generation_time": round(generation_time, 2)
        }

        logger.info("Generated: {} tokens in {:.2f}s",
                    len(self.model_loader.tokenizer.encode(answer)), generation_time)

        return result