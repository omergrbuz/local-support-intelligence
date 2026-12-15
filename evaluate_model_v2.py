"""Evaluate the existing local LLM pipeline on a held-out CSV dataset.

Run from the project root with the virtual environment activated:
    python evaluate_model_v2.py

Keep SYSTEM_PROMPT unchanged while running this evaluation.
"""
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from test_llm import analyze_ticket


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "data" / "evaluation_v2.csv"
RESULTS_PATH = BASE_DIR / "data" / "evaluation_v2_results.csv"

CATEGORY_LABELS = [
    "shipping",
    "payment",
    "refund",
    "product_quality",
    "technical",
    "customer_service",
    "other",
]
SENTIMENT_LABELS = ["positive", "negative", "neutral", "mixed"]
REQUIRED_COLUMNS = {
    "review_id",
    "review_text",
    "expected_category",
    "expected_sentiment",
}


def print_metrics(title, y_true, y_pred, labels):
    print(f"\n{title}")
    print("=" * 65)
    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            zero_division=0,
            digits=3,
        )
    )
    print("Accuracy:", round(accuracy_score(y_true, y_pred), 4))
    print("Macro F1:", round(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0), 4))

    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    matrix_df = pd.DataFrame(
        matrix,
        index=[f"actual:{label}" for label in labels],
        columns=[f"pred:{label}" for label in labels],
    )
    print("Confusion matrix:")
    print(matrix_df.to_string())


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}\n"
            "Place evaluation_v2.csv inside the project's data folder."
        )

    df = pd.read_csv(DATASET_PATH, encoding="utf-8-sig")
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Evaluation dataset is empty.")
    if df["review_id"].duplicated().any():
        raise ValueError("review_id values must be unique in the evaluation dataset.")

    df["review_text"] = df["review_text"].fillna("").astype(str)
    if (df["review_text"].str.strip() == "").any():
        raise ValueError("Evaluation dataset contains empty review_text values.")

    unknown_categories = set(df["expected_category"]) - set(CATEGORY_LABELS)
    unknown_sentiments = set(df["expected_sentiment"]) - set(SENTIMENT_LABELS)
    if unknown_categories or unknown_sentiments:
        raise ValueError(
            f"Unknown labels. Categories={sorted(unknown_categories)}, "
            f"sentiments={sorted(unknown_sentiments)}"
        )

    print(f"Loaded {len(df)} evaluation examples.")
    print("Category distribution:")
    print(df["expected_category"].value_counts().sort_index().to_string())
    print("Sentiment distribution:")
    print(df["expected_sentiment"].value_counts().sort_index().to_string())

    # Warm-up is measured separately and excluded from evaluation metrics.
    warmup_seconds = None
    print("\nWarming up the local model (not included in metrics)...")
    try:
        warmup_start = time.perf_counter()
        analyze_ticket("Merhaba, bu bir model ısınma testidir.")
        warmup_seconds = time.perf_counter() - warmup_start
        print(f"Warm-up time: {warmup_seconds:.2f} seconds")
    except Exception as exc:
        print(f"Warm-up failed; continuing with scored examples. Reason: {exc}")

    records = []
    category_true, category_pred = [], []
    sentiment_true, sentiment_pred = [], []
    latencies = []

    for i, row in enumerate(df.itertuples(index=False), start=1):
        print(f"Evaluating {i}/{len(df)} — {row.review_id}", flush=True)
        start = time.perf_counter()
        try:
            prediction = analyze_ticket(row.review_text)
            latency = time.perf_counter() - start
            latencies.append(latency)

            category_true.append(row.expected_category)
            category_pred.append(prediction.category)
            sentiment_true.append(row.expected_sentiment)
            sentiment_pred.append(prediction.sentiment)

            records.append({
                "review_id": row.review_id,
                "review_text": row.review_text,
                "expected_category": row.expected_category,
                "predicted_category": prediction.category,
                "category_correct": prediction.category == row.expected_category,
                "expected_sentiment": row.expected_sentiment,
                "predicted_sentiment": prediction.sentiment,
                "sentiment_correct": prediction.sentiment == row.expected_sentiment,
                "priority": prediction.priority,
                "requires_human_review": prediction.requires_human_review,
                "latency_seconds": round(latency, 3),
                "status": "success",
                "error": None,
            })
        except Exception as exc:
            latency = time.perf_counter() - start
            records.append({
                "review_id": row.review_id,
                "review_text": row.review_text,
                "expected_category": row.expected_category,
                "predicted_category": None,
                "category_correct": False,
                "expected_sentiment": row.expected_sentiment,
                "predicted_sentiment": None,
                "sentiment_correct": False,
                "priority": None,
                "requires_human_review": None,
                "latency_seconds": round(latency, 3),
                "status": "failed",
                "error": str(exc),
            })
            print(f"  FAILED: {exc}")

    results_df = pd.DataFrame(records)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_PATH, index=False, encoding="utf-8-sig")

    successes = sum(record["status"] == "success" for record in records)
    failures = len(records) - successes
    print("\nEVALUATION COVERAGE")
    print("=" * 65)
    print(f"Dataset examples: {len(df)}")
    print(f"Successful predictions: {successes}")
    print(f"Failed predictions: {failures}")
    print(f"Coverage: {successes / len(df):.1%}")

    if successes:
        print_metrics("CATEGORY EVALUATION", category_true, category_pred, CATEGORY_LABELS)
        print_metrics("SENTIMENT EVALUATION", sentiment_true, sentiment_pred, SENTIMENT_LABELS)

    if latencies:
        print("\nLATENCY BENCHMARK (warm-up excluded)")
        print("=" * 65)
        print(f"Mean:   {np.mean(latencies):.3f} sec")
        print(f"Median: {np.median(latencies):.3f} sec")
        print(f"P95:    {np.percentile(latencies, 95):.3f} sec")
        print(f"Min:    {np.min(latencies):.3f} sec")
        print(f"Max:    {np.max(latencies):.3f} sec")
        print(f"Total scored inference time: {np.sum(latencies):.2f} sec")
        print(f"Throughput: {successes / np.sum(latencies):.3f} reviews/sec")

    print(f"\nDetailed predictions saved to: {RESULTS_PATH}")

    misclassified = results_df[
        (results_df["status"] == "success")
        & (
            (~results_df["category_correct"])
            | (~results_df["sentiment_correct"])
        )
    ]
    if not misclassified.empty:
        print("\nMISCLASSIFIED EXAMPLES")
        print("=" * 65)
        for row in misclassified.itertuples(index=False):
            print(f"{row.review_id}: {row.review_text}")
            print(
                f"  Category: expected={row.expected_category}, "
                f"predicted={row.predicted_category}"
            )
            print(
                f"  Sentiment: expected={row.expected_sentiment}, "
                f"predicted={row.predicted_sentiment}"
            )


if __name__ == "__main__":
    main()