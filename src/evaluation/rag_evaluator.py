"""RAG evaluation using RAGAS metrics."""
import logging
from typing import List, Dict, Any, Optional
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)

logger = logging.getLogger(__name__)


class RAGEvaluator:
    """Evaluates RAG system performance using RAGAS."""
    
    def __init__(self):
        """Initialize RAG evaluator."""
        self.metrics = [
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall
        ]
    
    def evaluate(
        self,
        questions: List[str],
        ground_truths: List[str],
        answers: List[str],
        contexts: List[List[str]]
    ) -> Dict[str, Any]:
        """
        Evaluate RAG system performance.
        
        Args:
            questions: List of questions
            ground_truths: List of ground truth answers
            answers: List of generated answers
            contexts: List of context lists for each question
            
        Returns:
            Dictionary with evaluation metrics
        """
        try:
            logger.info(f"Evaluating {len(questions)} examples")
            
            # Prepare dataset
            dataset_dict = {
                "question": questions,
                "ground_truth": ground_truths,
                "answer": answers,
                "contexts": contexts
            }
            dataset = Dataset.from_dict(dataset_dict)
            
            # Run evaluation
            result = evaluate(
                dataset=dataset,
                metrics=self.metrics
            )
            
            # Extract scores
            scores = {
                "faithfulness": result["faithfulness"],
                "answer_relevancy": result["answer_relevancy"],
                "context_precision": result["context_precision"],
                "context_recall": result["context_recall"]
            }
            
            # Calculate average
            scores["average"] = sum(scores.values()) / len(scores)
            
            logger.info(f"Evaluation complete. Average score: {scores['average']:.3f}")
            return scores
            
        except Exception as e:
            logger.error(f"Error during evaluation: {e}")
            return {"error": str(e)}

