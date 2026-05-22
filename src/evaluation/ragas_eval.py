"""RAGAS 评估模块：从上下文相关性、答案真实性、忠实度三个维度量化评估 RAG 质量"""

from typing import Sequence

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy,
)


def build_eval_dataset(
    questions: list[str],
    answers: list[str],
    contexts: list[list[str]],
    ground_truths: list[str] | None = None,
) -> Dataset:
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
    }
    if ground_truths:
        # RAGAS 0.2+ 用 reference 替代 ground_truth
        data["reference"] = ground_truths
    return Dataset.from_dict(data)


def run_ragas_evaluation(
    questions: list[str],
    answers: list[str],
    contexts: list[list[str]],
    ground_truths: list[str] | None = None,
) -> dict:
    """运行 RAGAS 评估并返回各维度分数"""
    dataset = build_eval_dataset(questions, answers, contexts, ground_truths)

    metrics = [context_precision, faithfulness, answer_relevancy]
    if ground_truths:
        metrics.append(context_recall)

    result = evaluate(dataset, metrics=metrics)
    return {
        "context_precision": float(result["context_precision"]),
        "faithfulness": float(result["faithfulness"]),
        "answer_relevancy": float(result["answer_relevancy"]),
        **(
            {"context_recall": float(result["context_recall"])}
            if ground_truths and "context_recall" in result
            else {}
        ),
    }


def evaluate_with_baseline(
    questions: list[str],
    answers: list[str],
    contexts: list[list[str]],
    ground_truths: list[str] | None = None,
) -> dict:
    """评估并返回带判定结果的报告"""
    scores = run_ragas_evaluation(questions, answers, contexts, ground_truths)

    def grade(score: float) -> str:
        if score >= 0.8:
            return "优秀"
        elif score >= 0.6:
            return "良好"
        elif score >= 0.4:
            return "一般"
        return "需改进"

    return {
        "scores": scores,
        "grades": {k: grade(v) for k, v in scores.items()},
        "summary": f"综合评估: {', '.join(f'{k}={v:.2f}({grade(v)})' for k, v in scores.items())}",
    }
