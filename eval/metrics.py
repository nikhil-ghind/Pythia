"""
RAGAS-style evaluation metrics for Pythia.

Implements:
- Faithfulness: does the answer contradict the retrieved context?
- Answer Relevance: is the answer on-topic with the question?
- Context Precision: are the top retrieved chunks relevant?
- Latency tracking: p50 / p95 / p99 end-to-end latency

Uses Claude to score faithfulness and relevance (LLM-as-judge pattern).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any

import anthropic

logger = logging.getLogger(__name__)


@dataclass
class EvalSample:
    """A single evaluation data point."""

    question_id: str
    question: str
    expected_answer: str
    generated_answer: str
    retrieved_chunks: list[dict[str, Any]]
    latency_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MetricScore:
    """Result of a single metric evaluation."""

    metric_name: str
    score: float  # 0.0 to 1.0
    reasoning: str = ""
    raw_response: str = ""


@dataclass
class EvalResult:
    """Complete evaluation result for a single sample."""

    sample_id: str
    faithfulness: float
    answer_relevance: float
    context_precision: float
    latency_ms: float
    scores: list[MetricScore] = field(default_factory=list)


class RAGASMetrics:
    """
    RAGAS-style metrics using Claude as the judge.

    Scores are in [0.0, 1.0] where 1.0 is best.
    """

    def __init__(self, model: str = "claude-sonnet-4-6") -> None:
        self._client = anthropic.AsyncAnthropic()
        self._model = model

    async def faithfulness(
        self,
        question: str,
        answer: str,
        contexts: list[str],
    ) -> MetricScore:
        """
        Faithfulness: fraction of answer claims that are supported by the context.

        A faithful answer does not contain information not present in the context
        or directly contradictory to it.

        Args:
            question: The user's question.
            answer: The generated answer to evaluate.
            contexts: List of retrieved context strings.

        Returns:
            MetricScore with score in [0, 1].
        """
        if not contexts or not answer:
            return MetricScore(
                metric_name="faithfulness",
                score=0.0,
                reasoning="No context or answer provided.",
            )

        context_str = "\n\n".join(f"[Context {i+1}]: {c}" for i, c in enumerate(contexts[:5]))

        prompt = f"""You are evaluating whether an AI-generated answer is faithful to the provided context.

Question: {question}

Retrieved Context:
{context_str}

Generated Answer:
{answer}

Evaluate faithfulness: Does the answer contain ONLY information that can be supported by the context above?
- Score 1.0: Every claim in the answer is directly supported by the context
- Score 0.5: Some claims are supported, some are generic/commonsense
- Score 0.0: The answer contains significant information not in the context or contradicts it

Respond with:
SCORE: [0.0-1.0]
REASONING: [brief explanation]"""

        return await self._llm_score(prompt, "faithfulness")

    async def answer_relevance(
        self,
        question: str,
        answer: str,
    ) -> MetricScore:
        """
        Answer relevance: does the answer address the question?

        Args:
            question: The user's question.
            answer: The generated answer.

        Returns:
            MetricScore with score in [0, 1].
        """
        if not answer:
            return MetricScore(metric_name="answer_relevance", score=0.0, reasoning="Empty answer.")

        prompt = f"""Evaluate whether the following answer is relevant and responsive to the question.

Question: {question}

Answer:
{answer}

Scoring criteria:
- Score 1.0: Answer directly and completely addresses the question
- Score 0.7: Answer is mostly relevant but misses some aspects
- Score 0.4: Answer is partially relevant or too generic
- Score 0.0: Answer does not address the question

Respond with:
SCORE: [0.0-1.0]
REASONING: [brief explanation]"""

        return await self._llm_score(prompt, "answer_relevance")

    async def context_precision(
        self,
        question: str,
        contexts: list[str],
    ) -> MetricScore:
        """
        Context precision: what fraction of retrieved chunks are relevant?

        Args:
            question: The user's question.
            contexts: Retrieved context strings (in rank order).

        Returns:
            MetricScore with score in [0, 1].
        """
        if not contexts:
            return MetricScore(metric_name="context_precision", score=0.0, reasoning="No contexts.")

        context_str = "\n\n".join(
            f"[Context {i+1}]: {c[:300]}..." if len(c) > 300 else f"[Context {i+1}]: {c}"
            for i, c in enumerate(contexts[:5])
        )

        prompt = f"""Evaluate how precisely the retrieved context matches the question.

Question: {question}

Retrieved Context (in rank order):
{context_str}

Score context precision:
- Score 1.0: All retrieved chunks are directly relevant to answering the question
- Score 0.7: Most chunks are relevant, 1-2 are off-topic
- Score 0.4: Half the chunks are relevant
- Score 0.0: No retrieved chunks help answer the question

Respond with:
SCORE: [0.0-1.0]
REASONING: [brief explanation including which contexts are relevant/irrelevant]"""

        return await self._llm_score(prompt, "context_precision")

    async def evaluate_sample(self, sample: EvalSample) -> EvalResult:
        """
        Run all RAGAS metrics on a single sample.

        Args:
            sample: The evaluation sample to score.

        Returns:
            EvalResult with all metric scores.
        """
        contexts = [c.get("text", "") for c in sample.retrieved_chunks]

        # Run metrics concurrently
        import asyncio

        faith_task = self.faithfulness(sample.question, sample.generated_answer, contexts)
        relevance_task = self.answer_relevance(sample.question, sample.generated_answer)
        precision_task = self.context_precision(sample.question, contexts)

        faith, relevance, precision = await asyncio.gather(
            faith_task, relevance_task, precision_task
        )

        return EvalResult(
            sample_id=sample.question_id,
            faithfulness=faith.score,
            answer_relevance=relevance.score,
            context_precision=precision.score,
            latency_ms=sample.latency_ms,
            scores=[faith, relevance, precision],
        )

    async def _llm_score(self, prompt: str, metric_name: str) -> MetricScore:
        """Use Claude to produce a numeric score from a scoring prompt."""
        import re

        try:
            response = await self._client.messages.create(
                model=self._model,
                max_tokens=512,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.content[0].text if response.content else ""

            # Parse score
            score_match = re.search(r"SCORE:\s*([\d.]+)", text)
            reasoning_match = re.search(r"REASONING:\s*(.+?)(?:\n|$)", text, re.DOTALL)

            score = float(score_match.group(1)) if score_match else 0.5
            score = max(0.0, min(1.0, score))  # Clamp to [0, 1]
            reasoning = reasoning_match.group(1).strip() if reasoning_match else text[:200]

            return MetricScore(
                metric_name=metric_name,
                score=score,
                reasoning=reasoning,
                raw_response=text,
            )

        except anthropic.APIError as exc:
            logger.warning("LLM scoring failed for %s: %s", metric_name, exc)
            return MetricScore(
                metric_name=metric_name,
                score=0.5,
                reasoning=f"Scoring failed: {exc}",
            )


# ---------------------------------------------------------------------------
# Latency Tracker
# ---------------------------------------------------------------------------


class LatencyTracker:
    """
    Track and compute latency percentiles.

    Accumulates latency samples and computes p50/p95/p99.
    """

    def __init__(self) -> None:
        self._samples: list[float] = []

    def record(self, latency_ms: float) -> None:
        """Record a latency sample in milliseconds."""
        self._samples.append(latency_ms)

    def _percentile(self, samples: list[float], p: float) -> float:
        """Compute a percentile using linear interpolation."""
        if not samples:
            return 0.0
        sorted_samples = sorted(samples)
        n = len(sorted_samples)
        idx = (p / 100.0) * (n - 1)
        lower = int(idx)
        upper = lower + 1
        if upper >= n:
            return sorted_samples[-1]
        frac = idx - lower
        return sorted_samples[lower] * (1 - frac) + sorted_samples[upper] * frac

    def p50(self) -> float:
        return self._percentile(self._samples, 50)

    def p95(self) -> float:
        return self._percentile(self._samples, 95)

    def p99(self) -> float:
        return self._percentile(self._samples, 99)

    def mean(self) -> float:
        if not self._samples:
            return 0.0
        return sum(self._samples) / len(self._samples)

    def count(self) -> int:
        return len(self._samples)

    def summary(self) -> dict[str, float]:
        return {
            "count": self.count(),
            "mean_ms": round(self.mean(), 2),
            "p50_ms": round(self.p50(), 2),
            "p95_ms": round(self.p95(), 2),
            "p99_ms": round(self.p99(), 2),
        }
