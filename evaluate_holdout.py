"""
Evaluate the current SYSTEM_PROMPT against a fixed holdout dataset.

Run from the project root:
    python evaluate_holdout.py --model qwen3.5:4b
    python evaluate_holdout.py --model gemma3:4b

The script imports SYSTEM_PROMPT and TicketAnalysis from test_llm.py.
Keep SYSTEM_PROMPT unchanged between model runs for a fair comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import pandas as pd
from ollama import chat
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from test_llm import SYSTEM_PROMPT, TicketAnalysis


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "data" / "evaluation_holdout.csv"

CATEGORY_LABELS = [
    "shipping",
    "payment",
    "refund",
    "product_quality",
    "technical",
    "customer_service",
    "other",
]

SENTIMENT_LABELS = [
    "positive",
    "negative",
    "neutral",
    "mixed",
]


def run_model(model_name: str, review_text: str) -> TicketAnalysis:
    """Send one review to Ollama and validate the structured response."""
    response = chat(
        model=model_name,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": review_text},
        ],
        format=TicketAnalysis.model_json_schema(),
        think=False,
        options={
            "temperature": 0,
            "num_ctx": 4096,
            "seed": 42,
        },
        keep_alive="5m",
    )
    return TicketAnalysis.model_validate_json(response.message.content)


def safe_model_slug(model_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", model_name).strip("_").lower()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a reproducible holdout evaluation for an Ollama model."
    )
    parser.add_argument(
        "--model",
        default="qwen3.5:4b",
        help="Ollama model tag, e.g. qwen3.5:4b or gemma3:4b",
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
        help="Path to the holdout CSV file",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = (BASE_DIR / dataset_path).resolve()

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    if not SYSTEM_PROMPT.strip():
        raise ValueError("SYSTEM_PROMPT is empty in test_llm.py")

    df = pd.read_csv(dataset_path)
    required_columns = {
        "review_id",
        "review_text",
        "expected_category",
        "expected_sentiment",
    }
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing dataset columns: {sorted(missing)}")

    if df[list(required_columns)].isna().any().any():
        raise ValueError("The holdout dataset contains empty required fields.")

    if df["review_id"].duplicated().any():
        raise ValueError("review_id values must be unique.")

    print(f"Model: {args.model}")
    print(f"Dataset: {dataset_path}")
    print(f"Loaded {len(df)} holdout examples.")
    print(f"Prompt SHA-256: {hashlib.sha256(SYSTEM_PROMPT.encode('utf-8')).hexdigest()}")
    print("\nWarming up the model (excluded from metrics)...")

    warmup_start = time.perf_counter()
    run_model(
        args.model,
        "Bu bir model ısınma testidir. Kısa ve yapılandırılmış bir yanıt üret.",
    )
    warmup_seconds = time.perf_counter() - warmup_start
    print(f"Warm-up time: {warmup_seconds:.3f} seconds\n")

    results: list[dict] = []
    latencies: list[float] = []

    for index, row in enumerate(df.itertuples(index=False), start=1):
        print(f"Evaluating {index}/{len(df)} — {row.review_id}")
        started = time.perf_counter()

        try:
            prediction = run_model(args.model, str(row.review_text))
            latency = time.perf_counter() - started
            latencies.append(latency)

            results.append(
                {
                    "review_id": row.review_id,
                    "review_text": row.review_text,
                    "expected_category": row.expected_category,
                    "predicted_category": prediction.category,
                    "category_correct": prediction.category == row.expected_category,
                    "expected_sentiment": row.expected_sentiment,
                    "predicted_sentiment": prediction.sentiment,
                    "sentiment_correct": prediction.sentiment == row.expected_sentiment,
                    "priority": prediction.priority,
                    "summary": prediction.summary,
                    "requires_human_review": prediction.requires_human_review,
                    "latency_seconds": round(latency, 4),
                    "status": "success",
                    "error": None,
                }
            )
        except Exception as exc:
            latency = time.perf_counter() - started
            results.append(
                {
                    "review_id": row.review_id,
                    "review_text": row.review_text,
                    "expected_category": row.expected_category,
                    "predicted_category": None,
                    "category_correct": False,
                    "expected_sentiment": row.expected_sentiment,
                    "predicted_sentiment": None,
                    "sentiment_correct": False,
                    "priority": None,
                    "summary": None,
                    "requires_human_review": None,
                    "latency_seconds": round(latency, 4),
                    "status": "failed",
                    "error": repr(exc),
                }
            )
            print(f"  ERROR: {exc}")

    results_df = pd.DataFrame(results)
    successful = results_df[results_df["status"] == "success"].copy()
    failed_count = int((results_df["status"] == "failed").sum())
    coverage = len(successful) / len(df) if len(df) else 0.0

    slug = safe_model_slug(args.model)
    data_dir = BASE_DIR / "data"
    data_dir.mkdir(exist_ok=True)
    results_path = data_dir / f"holdout_{slug}_results.csv"
    summary_path = data_dir / f"holdout_{slug}_summary.json"

    results_df.to_csv(results_path, index=False, encoding="utf-8-sig")

    print("\nEVALUATION COVERAGE")
    print("=" * 65)
    print(f"Dataset examples: {len(df)}")
    print(f"Successful predictions: {len(successful)}")
    print(f"Failed predictions: {failed_count}")
    print(f"Coverage: {coverage:.1%}")

    dataset_sha256 = hashlib.sha256(dataset_path.read_bytes()).hexdigest()

    summary = {
        "model": args.model,
        "dataset": str(dataset_path),
        "dataset_sha256": dataset_sha256,
        "dataset_size": int(len(df)),
        "successful_predictions": int(len(successful)),
        "failed_predictions": failed_count,
        "coverage": round(coverage, 4),
        "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "warmup_seconds_excluded": round(warmup_seconds, 4),
    }

    if len(successful):
        y_cat_true = successful["expected_category"].tolist()
        y_cat_pred = successful["predicted_category"].tolist()
        y_sent_true = successful["expected_sentiment"].tolist()
        y_sent_pred = successful["predicted_sentiment"].tolist()

        cat_report = classification_report(
            y_cat_true,
            y_cat_pred,
            labels=CATEGORY_LABELS,
            zero_division=0,
            output_dict=True,
        )
        sent_report = classification_report(
            y_sent_true,
            y_sent_pred,
            labels=SENTIMENT_LABELS,
            zero_division=0,
            output_dict=True,
        )

        cat_cm = confusion_matrix(
            y_cat_true, y_cat_pred, labels=CATEGORY_LABELS
        )
        sent_cm = confusion_matrix(
            y_sent_true, y_sent_pred, labels=SENTIMENT_LABELS
        )

        print("\nCATEGORY EVALUATION")
        print("=" * 65)
        print(
            classification_report(
                y_cat_true,
                y_cat_pred,
                labels=CATEGORY_LABELS,
                zero_division=0,
                digits=3,
            )
        )
        print(f"Category accuracy: {accuracy_score(y_cat_true, y_cat_pred):.4f}")
        print("Category confusion matrix (rows=true, columns=predicted):")
        print(pd.DataFrame(
            cat_cm,
            index=[f"actual:{x}" for x in CATEGORY_LABELS],
            columns=[f"pred:{x}" for x in CATEGORY_LABELS],
        ).to_string())

        print("\nSENTIMENT EVALUATION")
        print("=" * 65)
        print(
            classification_report(
                y_sent_true,
                y_sent_pred,
                labels=SENTIMENT_LABELS,
                zero_division=0,
                digits=3,
            )
        )
        print(f"Sentiment accuracy: {accuracy_score(y_sent_true, y_sent_pred):.4f}")
        print("Sentiment confusion matrix (rows=true, columns=predicted):")
        print(pd.DataFrame(
            sent_cm,
            index=[f"actual:{x}" for x in SENTIMENT_LABELS],
            columns=[f"pred:{x}" for x in SENTIMENT_LABELS],
        ).to_string())

        print("\nLATENCY BENCHMARK (warm-up excluded)")
        print("=" * 65)
        mean_latency = float(successful["latency_seconds"].mean())
        median_latency = float(successful["latency_seconds"].median())
        p95_latency = float(successful["latency_seconds"].quantile(0.95))
        min_latency = float(successful["latency_seconds"].min())
        max_latency = float(successful["latency_seconds"].max())
        total_scored_time = float(successful["latency_seconds"].sum())
        throughput = len(successful) / total_scored_time if total_scored_time else 0.0

        print(f"Mean:   {mean_latency:.3f} sec")
        print(f"Median: {median_latency:.3f} sec")
        print(f"P95:    {p95_latency:.3f} sec")
        print(f"Min:    {min_latency:.3f} sec")
        print(f"Max:    {max_latency:.3f} sec")
        print(f"Total scored inference time: {total_scored_time:.2f} sec")
        print(f"Throughput: {throughput:.3f} reviews/sec")

        print("\nMISCLASSIFIED EXAMPLES")
        print("=" * 65)
        errors = successful[
            (~successful["category_correct"]) | (~successful["sentiment_correct"])
        ]
        if errors.empty:
            print("No misclassified examples.")
        else:
            for item in errors.itertuples(index=False):
                print(f"{item.review_id}: {item.review_text}")
                if not item.category_correct:
                    print(
                        f"  Category: expected={item.expected_category}, "
                        f"predicted={item.predicted_category}"
                    )
                if not item.sentiment_correct:
                    print(
                        f"  Sentiment: expected={item.expected_sentiment}, "
                        f"predicted={item.predicted_sentiment}"
                    )

        summary.update(
            {
                "category_accuracy": round(accuracy_score(y_cat_true, y_cat_pred), 4),
                "category_macro_f1": round(cat_report["macro avg"]["f1-score"], 4),
                "sentiment_accuracy": round(accuracy_score(y_sent_true, y_sent_pred), 4),
                "sentiment_macro_f1": round(sent_report["macro avg"]["f1-score"], 4),
                "mixed_recall": round(sent_report["mixed"]["recall"], 4),
                "mean_latency_seconds": round(mean_latency, 4),
                "median_latency_seconds": round(median_latency, 4),
                "p95_latency_seconds": round(p95_latency, 4),
                "min_latency_seconds": round(min_latency, 4),
                "max_latency_seconds": round(max_latency, 4),
                "total_scored_inference_seconds": round(total_scored_time, 4),
                "throughput_reviews_per_second": round(throughput, 4),
            }
        )

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print(f"\nDetailed predictions saved to: {results_path}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
