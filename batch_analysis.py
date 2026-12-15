
import pandas as pd

from pathlib import Path
from test_llm import analyze_ticket

from database import save_results_to_db


# Dosya yolları
INPUT_FILE = Path("data/reviews.csv")
OUTPUT_FILE = Path("data/analysis_results.csv")


def process_reviews():

    # 1. CSV dosyasını oku
    df = pd.read_csv(INPUT_FILE)

    # 2. Gerekli kolonları kontrol et
    required_columns = {"review_id", "review_text"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"CSV dosyasında şu kolonlar bulunmalı: "
            f"{required_columns}"
        )

    results = []

    total = len(df)

    print(f"Toplam {total} yorum bulundu.\n")

    # 3. Her yorumu sırayla analiz et
    for index, row in df.iterrows():

        review_id = row["review_id"]
        review_text = row["review_text"]

        print(f"Analyzing {index + 1}/{total}...")

        try:

            if pd.isna(review_text) or not str(review_text).strip():
                raise ValueError("Yorum boş.")

            analysis = analyze_ticket(str(review_text))

            # 4. Analiz sonucunu kaydet
            result = {
                "review_id": review_id,
                "review_text": review_text,
                **analysis.model_dump(),
                "status": "success",
                "error": None
            }

            print(
                f"Category: {analysis.category} | "
                f"Sentiment: {analysis.sentiment}"
            )

        except Exception as error:

            result = {
                "review_id": review_id,
                "review_text": review_text,
                "status": "failed",
                "error": str(error)
            }

            print(f"Error: {error}")

        results.append(result)

    # 5. Sonuçları DataFrame'e dönüştür
    results_df = pd.DataFrame(results)

    # 6. Yeni CSV dosyasına kaydet
    results_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )
    
    save_results_to_db(results)

    successful = sum(
        result["status"] == "success"
        for result in results
    )

    print("\nPROCESS COMPLETED")
    print("----------------------")
    print(f"Total: {total}")
    print(f"Successful: {successful}")
    print(f"Failed: {total - successful}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    process_reviews()
