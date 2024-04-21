"""
LangFuse dataset eval runner for Pythia.

Runs the eval dataset against:
1. Pythia agent pipeline (retrieve → reason → synthesize)
2. Baseline: single Claude call with no retrieval

Compares answer quality (RAGAS metrics) and latency (p50/p95/p99),
logs results to LangFuse datasets, and prints a score table.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import anthropic
import httpx

from .metrics import EvalResult, EvalSample, LatencyTracker, RAGASMetrics

logger = logging.getLogger(__name__)

DATASET_PATH = Path(__file__).parent / "dataset.json"
DEFAULT_API_URL = "http://localhost:8000"
DEFAULT_CONCURRENCY = 3  # Concurrent eval requests


# ---------------------------------------------------------------------------
# Baseline: single Claude call, no retrieval
# ---------------------------------------------------------------------------


async def run_baseline(question: str) -> tuple[str, float]:
    """
    Run a single Claude call with no retrieval as the baseline.

    Args:
        question: The question to answer.

    Returns:
        (answer, latency_ms)
    """
    client = anthropic.AsyncAnthropic()
    start = time.monotonic()

    try:
        response = await client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Answer the following technical question concisely and accurately:\n\n{question}"
                    ),
                }
            ],
        )
        answer = response.content[0].text if response.content else ""
    except anthropic.APIError as exc:
        logger.warning("Baseline Claude call failed: %s", exc)
        answer = f"Error: {exc}"

    latency_ms = (time.monotonic() - start) * 1000
    return answer, latency_ms


# ---------------------------------------------------------------------------
# Pythia pipeline call via HTTP API
# ---------------------------------------------------------------------------


async def run_pythia(
    question: str,
    api_url: str,
    api_key: str,
    http_client: httpx.AsyncClient,
) -> tuple[str, list[dict[str, Any]], float, int]:
    """
    Call the Pythia API for a question.

    Args:
        question: The question to ask.
        api_url: Base URL of the Pythia API.
        api_key: API key for authentication.
        http_client: Shared async HTTP client.

    Returns:
        (answer, sources, latency_ms, iterations)
    """
    start = time.monotonic()

    try:
        response = await http_client.post(
            f"{api_url}/search",
            json={
                "query": question,
                "namespace": "docs",
                "top_k": 5,
                "use_cache": True,
            },
            headers={"X-API-Key": api_key},
            timeout=60.0,
        )
        response.raise_for_status()
        data = response.json()

        answer = data.get("answer", "")
        sources = data.get("sources", [])
        iterations = data.get("iterations", 0)

    except httpx.HTTPStatusError as exc:
        logger.warning("Pythia API error %d: %s", exc.response.status_code, exc.response.text[:200])
        answer = f"API error: {exc.response.status_code}"
        sources = []
        iterations = 0
    except Exception as exc:
        logger.warning("Pythia API call failed: %s", exc)
        answer = f"Error: {exc}"
        sources = []
        iterations = 0

    latency_ms = (time.monotonic() - start) * 1000
    return answer, sources, latency_ms, iterations


# ---------------------------------------------------------------------------
# LangFuse Dataset Eval Runner
# ---------------------------------------------------------------------------


class BenchmarkRunner:
    """
    Runs the Pythia evaluation benchmark.

    Compares Pythia agent vs baseline Claude call on all dataset questions.
    Logs results to LangFuse and prints a formatted score table.
    """

    def __init__(
        self,
        api_url: str = DEFAULT_API_URL,
        api_key: str | None = None,
        langfuse_secret_key: str | None = None,
        langfuse_public_key: str | None = None,
        langfuse_host: str = "https://cloud.langfuse.com",
        concurrency: int = DEFAULT_CONCURRENCY,
    ) -> None:
        self.api_url = api_url
        self.api_key = api_key or os.environ.get("PYTHIA_API_KEY", "dev")
        self.concurrency = concurrency
        self._metrics = RAGASMetrics()
        self._langfuse = None

        lf_secret = langfuse_secret_key or os.environ.get("LANGFUSE_SECRET_KEY", "")
        lf_public = langfuse_public_key or os.environ.get("LANGFUSE_PUBLIC_KEY", "")

        if lf_secret and lf_public:
            try:
                from langfuse import Langfuse
                self._langfuse = Langfuse(
                    secret_key=lf_secret,
                    public_key=lf_public,
                    host=langfuse_host,
                )
                logger.info("LangFuse client initialized for benchmarking.")
            except Exception as exc:
                logger.warning("LangFuse initialization failed: %s", exc)

    def load_dataset(self) -> list[dict[str, Any]]:
        """Load the evaluation dataset from JSON."""
        with open(DATASET_PATH) as f:
            return json.load(f)

    async def run(self) -> dict[str, Any]:
        """
        Run the full benchmark suite.

        Returns:
            Summary dict with per-category and overall metrics.
        """
        dataset = self.load_dataset()
        logger.info("Starting benchmark with %d questions.", len(dataset))

        pythia_latency = LatencyTracker()
        baseline_latency = LatencyTracker()

        pythia_results: list[EvalResult] = []
        baseline_results: list[EvalResult] = []

        semaphore = asyncio.Semaphore(self.concurrency)

        async with httpx.AsyncClient() as http_client:
            tasks = [
                self._eval_one(
                    item=item,
                    http_client=http_client,
                    semaphore=semaphore,
                    pythia_latency=pythia_latency,
                    baseline_latency=baseline_latency,
                )
                for item in dataset
            ]

            results_pairs = await asyncio.gather(*tasks, return_exceptions=True)

        for result in results_pairs:
            if isinstance(result, Exception):
                logger.error("Eval task failed: %s", result)
                continue
            pythia_result, baseline_result = result
            if pythia_result:
                pythia_results.append(pythia_result)
            if baseline_result:
                baseline_results.append(baseline_result)

        # Build summary
        summary = self._build_summary(
            pythia_results,
            baseline_results,
            pythia_latency,
            baseline_latency,
        )

        # Log to LangFuse
        if self._langfuse:
            await self._log_to_langfuse(summary, pythia_results, baseline_results)

        # Print table
        self._print_table(summary)

        return summary

    async def _eval_one(
        self,
        item: dict[str, Any],
        http_client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
        pythia_latency: LatencyTracker,
        baseline_latency: LatencyTracker,
    ) -> tuple[EvalResult | None, EvalResult | None]:
        """Run Pythia + baseline for one question and compute metrics."""
        async with semaphore:
            question_id = item["id"]
            question = item["question"]
            expected = item["expected_answer"]

            logger.info("Evaluating question %s: '%s'", question_id, question[:60])

            # Run Pythia
            try:
                pythia_answer, sources, p_latency, iterations = await run_pythia(
                    question=question,
                    api_url=self.api_url,
                    api_key=self.api_key,
                    http_client=http_client,
                )
                pythia_latency.record(p_latency)

                pythia_sample = EvalSample(
                    question_id=question_id,
                    question=question,
                    expected_answer=expected,
                    generated_answer=pythia_answer,
                    retrieved_chunks=sources,
                    latency_ms=p_latency,
                    metadata={"source": "pythia", "iterations": iterations},
                )
                pythia_result = await self._metrics.evaluate_sample(pythia_sample)

            except Exception as exc:
                logger.error("Pythia eval failed for %s: %s", question_id, exc)
                pythia_result = None

            # Run baseline
            try:
                baseline_answer, b_latency = await run_baseline(question)
                baseline_latency.record(b_latency)

                baseline_sample = EvalSample(
                    question_id=question_id,
                    question=question,
                    expected_answer=expected,
                    generated_answer=baseline_answer,
                    retrieved_chunks=[],
                    latency_ms=b_latency,
                    metadata={"source": "baseline"},
                )
                baseline_result = await self._metrics.evaluate_sample(baseline_sample)

            except Exception as exc:
                logger.error("Baseline eval failed for %s: %s", question_id, exc)
                baseline_result = None

            return pythia_result, baseline_result

    def _build_summary(
        self,
        pythia: list[EvalResult],
        baseline: list[EvalResult],
        p_latency: LatencyTracker,
        b_latency: LatencyTracker,
    ) -> dict[str, Any]:
        """Aggregate eval results into a summary dict."""

        def avg(values: list[float]) -> float:
            return sum(values) / len(values) if values else 0.0

        p_faith = avg([r.faithfulness for r in pythia])
        p_rel = avg([r.answer_relevance for r in pythia])
        p_prec = avg([r.context_precision for r in pythia])

        b_faith = avg([r.faithfulness for r in baseline])
        b_rel = avg([r.answer_relevance for r in baseline])
        b_prec = avg([r.context_precision for r in baseline])

        # Latency reduction (positive = Pythia is faster)
        p95_reduction_pct = (
            (b_latency.p95() - p_latency.p95()) / b_latency.p95() * 100
            if b_latency.p95() > 0
            else 0.0
        )

        return {
            "pythia": {
                "faithfulness": round(p_faith, 3),
                "answer_relevance": round(p_rel, 3),
                "context_precision": round(p_prec, 3),
                "latency": p_latency.summary(),
                "samples": len(pythia),
            },
            "baseline": {
                "faithfulness": round(b_faith, 3),
                "answer_relevance": round(b_rel, 3),
                "context_precision": round(b_prec, 3),
                "latency": b_latency.summary(),
                "samples": len(baseline),
            },
            "comparison": {
                "faithfulness_delta": round(p_faith - b_faith, 3),
                "answer_relevance_delta": round(p_rel - b_rel, 3),
                "p95_latency_reduction_pct": round(p95_reduction_pct, 1),
                "meets_latency_target": p95_reduction_pct >= 40.0,
            },
        }

    async def _log_to_langfuse(
        self,
        summary: dict[str, Any],
        pythia: list[EvalResult],
        baseline: list[EvalResult],
    ) -> None:
        """Log benchmark results to LangFuse."""
        if not self._langfuse:
            return

        try:
            # Log overall scores as a run
            trace = self._langfuse.trace(
                name="benchmark_run",
                input={"dataset_size": len(pythia)},
                output=summary,
            )

            # Log individual scores
            for result in pythia:
                self._langfuse.score(
                    trace_id=trace.id,
                    name="faithfulness",
                    value=result.faithfulness,
                    comment=f"Question {result.sample_id}",
                )
                self._langfuse.score(
                    trace_id=trace.id,
                    name="answer_relevance",
                    value=result.answer_relevance,
                )
                self._langfuse.score(
                    trace_id=trace.id,
                    name="context_precision",
                    value=result.context_precision,
                )

            self._langfuse.flush()
            logger.info("Benchmark results logged to LangFuse.")

        except Exception as exc:
            logger.warning("Failed to log to LangFuse: %s", exc)

    def _print_table(self, summary: dict[str, Any]) -> None:
        """Print a formatted comparison table."""
        print("\n" + "=" * 70)
        print("PYTHIA BENCHMARK RESULTS")
        print("=" * 70)
        print(f"{'Metric':<30} {'Pythia':>12} {'Baseline':>12} {'Delta':>10}")
        print("-" * 70)

        p = summary["pythia"]
        b = summary["baseline"]
        c = summary["comparison"]

        metrics = [
            ("Faithfulness", p["faithfulness"], b["faithfulness"], c["faithfulness_delta"]),
            ("Answer Relevance", p["answer_relevance"], b["answer_relevance"], c["answer_relevance_delta"]),
            ("Context Precision", p["context_precision"], b["context_precision"], "N/A"),
        ]

        for name, pval, bval, delta in metrics:
            delta_str = f"{delta:+.3f}" if isinstance(delta, float) else str(delta)
            print(f"{name:<30} {pval:>12.3f} {bval:>12.3f} {delta_str:>10}")

        print("-" * 70)
        print(f"\n{'Latency (ms)':<30} {'Pythia':>12} {'Baseline':>12}")
        print("-" * 50)
        pl = p["latency"]
        bl = b["latency"]
        for key in ["p50_ms", "p95_ms", "p99_ms", "mean_ms"]:
            print(f"{key:<30} {pl.get(key, 0):>12.1f} {bl.get(key, 0):>12.1f}")

        print("-" * 70)
        reduction = c["p95_latency_reduction_pct"]
        target_met = "YES" if c["meets_latency_target"] else "NO"
        print(f"\np95 Latency Reduction: {reduction:.1f}% (Target: >=40%) → {target_met}")
        print("=" * 70 + "\n")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Pythia benchmark evaluation")
    parser.add_argument("--api-url", default=DEFAULT_API_URL, help="Pythia API base URL")
    parser.add_argument("--api-key", default=None, help="Pythia API key")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    args = parser.parse_args()

    runner = BenchmarkRunner(
        api_url=args.api_url,
        api_key=args.api_key,
        concurrency=args.concurrency,
    )

    summary = asyncio.run(runner.run())
    print("\nFull summary:")
    print(json.dumps(summary, indent=2))
