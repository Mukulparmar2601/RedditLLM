from typing import List, Dict
from loguru import logger
import json


class RAGEvaluator:

    @staticmethod
    def create_test_dataset(generator, test_questions):
        eval_records = []
        for question in test_questions:
            logger.info("Evaluating: '{}'", question[:60])
            result = generator.generate(question)
            eval_records.append({
                "question": question,
                "answer": result['answer'],
                "contexts": [s.get('url', '') for s in result['sources']],
                "retrieved_texts": [],
                "sources": result['sources'],
                "generation_time": result['generation_time']
            })
        return eval_records

    @staticmethod
    def custom_metrics(eval_records):
        metrics = {
            "num_evaluated": len(eval_records),
            "avg_answer_length_words": 0,
            "avg_generation_time_sec": 0,
            "empty_answer_rate": 0,
            "avg_sources_per_answer": 0,
            "unique_subreddits_used": 0,
            "avg_source_relevance": 0,
        }

        if not eval_records:
            return metrics

        answer_lengths = []
        gen_times = []
        empty_count = 0
        source_counts = []
        all_subreddits = []
        relevance_scores = []

        for record in eval_records:
            answer = record.get('answer', '')
            answer_lengths.append(len(answer.split()))
            gen_times.append(record.get('generation_time', 0))

            if not answer or answer.startswith("I couldn't find"):
                empty_count += 1

            sources = record.get('sources', [])
            source_counts.append(len(sources))

            for source in sources:
                all_subreddits.append(source.get('subreddit', ''))
                relevance_scores.append(source.get('relevance', 0))

        n = len(eval_records)
        metrics['avg_answer_length_words'] = round(sum(answer_lengths) / n, 1)
        metrics['avg_generation_time_sec'] = round(sum(gen_times) / n, 2)
        metrics['empty_answer_rate'] = round(empty_count / n, 3)
        metrics['avg_sources_per_answer'] = round(sum(source_counts) / n, 1)
        metrics['unique_subreddits_used'] = len(set(all_subreddits))

        if relevance_scores:
            metrics['avg_source_relevance'] = round(
                sum(relevance_scores) / len(relevance_scores), 4
            )

        logger.info("Evaluation results:\n{}", json.dumps(metrics, indent=2))
        return metrics

    @staticmethod
    def get_test_questions():
        return [
            "What's the best way to learn Python in 2024?",
            "How does garbage collection work in Python?",
            "What are the pros and cons of microservices vs monolith?",
            "How do I handle memory leaks in a Node.js application?",
            "What's the difference between random forest and gradient boosting?",
            "How should I structure a machine learning project?",
            "What are the best practices for feature engineering?",
            "Why is the sky blue?",
            "How does compound interest work?",
            "What's the most effective way to learn a new language?",
            "Is it worth getting a computer science degree?",
            "What's the best Linux distribution for beginners?",
            "Should I learn React or Vue.js?",
            "What's the best mechanical keyboard for programming?",
        ]


print("✅ RAGEvaluator ready")