
import time
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from test_llm import analyze_ticket


# 1. Load evaluation dataset
df = pd.read_csv("data/evaluation.csv")

category_labels = [
    "shipping",
    "payment",
    "refund",
    "product_quality",
    "technical",
    "customer_service",
    "other"
]

sentiment_labels = [
    "positive",
    "negative",
    "neutral",
    "mixed"
]


true_categories = []
pred_categories = []

true_sentiments = []
pred_sentiments = []

results = []

total_time = 0


# 2. Run model predictions
for row in df.itertuples(index=False):

    print(f"Evaluating {row.review_id}...")

    start_time = time.perf_counter()

    try:

        prediction = analyze_ticket(row.review_text)

        elapsed = time.perf_counter() - start_time
        total_time += elapsed

        true_categories.append(row.expected_category)
        pred_categories.append(prediction.category)

        true_sentiments.append(row.expected_sentiment)
        pred_sentiments.append(prediction.sentiment)

        results.append({
            "review_id": row.review_id,
            "review_text": row.review_text,
            "expected_category": row.expected_category,
            "predicted_category": prediction.category,
            "expected_sentiment": row.expected_sentiment,
            "predicted_sentiment": prediction.sentiment,
            "latency_seconds": round(elapsed, 2),
            "status": "success",
            "category_correct": (prediction.category == row.expected_category),
            "sentiment_correct": (prediction.sentiment == row.expected_sentiment)
        })

    except Exception as error:

        print(f"Error: {error}")


# 3. Category evaluation
print("\nCATEGORY EVALUATION")
print("=" * 50)

if true_categories:

    print(
        classification_report(
            true_categories,
            pred_categories,
            labels=category_labels,
            zero_division=0,
            digits=3
        )
    )

    print(
        "Category Accuracy:",
        round(
            accuracy_score(
                true_categories,
                pred_categories
            ),
            3
        )
    )

    print("Category Confusion Matrix:")

    print(
        confusion_matrix(
            true_categories,
            pred_categories,
            labels=category_labels
        )
    )


# 4. Sentiment evaluation
print("\nSENTIMENT EVALUATION")
print("=" * 50)

if true_sentiments:

    print(
        classification_report(
            true_sentiments,
            pred_sentiments,
            labels=sentiment_labels,
            zero_division=0,
            digits=3
        )
    )

    print(
        "Sentiment Accuracy:",
        round(
            accuracy_score(
                true_sentiments,
                pred_sentiments
            ),
            3
        )
    )


# 5. Latency evaluation
if results:

    average_latency = total_time / len(results)

    print("\nPERFORMANCE")
    print("=" * 50)

    print("Successful Evaluations:", len(results))
    print("Average Latency:", round(average_latency, 2), "seconds")
    print("Total Inference Time:", round(total_time, 2), "seconds")

    # 6. Export predictions
    pd.DataFrame(results).to_csv(
        "data/evaluation_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nResults saved to data/evaluation_results.csv")

else:

    print("No successful evaluations.")
