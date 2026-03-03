"""
Evaluation Script - Compute Mean Recall@10 on Train Set
Generates predictions on Test Set and saves CSV.
"""

import pandas as pd
import sys
import os
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.recommender import get_recommender

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_FILE = "/Users/jay/Downloads/SHL Recommender Sys/Gen_AI Dataset.xlsx"
OUTPUT_DIR = os.path.join(BASE_DIR, "evaluation")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_train_data(path: str) -> list:
    """Load labeled train data."""
    df = pd.read_excel(path, sheet_name="Train-Set")
    grouped = {}
    for _, row in df.iterrows():
        q = str(row["Query"]).strip()
        url = str(row["Assessment_url"]).strip()
        if q not in grouped:
            grouped[q] = []
        grouped[q].append(url)
    return [{"query": q, "relevant_urls": urls} for q, urls in grouped.items()]


def load_test_data(path: str) -> list:
    """Load unlabeled test queries."""
    df = pd.read_excel(path, sheet_name="Test-Set")
    return [str(q).strip() for q in df["Query"].tolist()]


def normalize_url(url: str) -> str:
    return url.strip().rstrip("/").replace(
        "https://www.shl.com/products/",
        "https://www.shl.com/solutions/products/"
    )

def run_evaluation():
    recommender = get_recommender()

    print("=" * 60)
    print("SHL ASSESSMENT RECOMMENDER - EVALUATION")
    print("=" * 60)

    # ── Train Evaluation ─────────────────────────────────────────────────────
    print("\n[1] Loading train data...")
    train_data = load_train_data(TRAIN_FILE)
    print(f"    Found {len(train_data)} labeled queries")

    print("\n[2] Running Recall@10 evaluation on train set...")
    recall_scores = []
    per_query = []

    for item in train_data:
        query = item["query"]
        relevant = {normalize_url(u) for u in item["relevant_urls"]}

        recommendations = recommender.recommend(query, top_k=10)
        rec_urls = {normalize_url(r["url"]) for r in recommendations}

        retrieved_relevant = len(relevant & rec_urls)
        recall = retrieved_relevant / len(relevant) if relevant else 0.0

        recall_scores.append(recall)
        per_query.append({
            "query": query[:80] + "...",
            "relevant": len(relevant),
            "retrieved_relevant": retrieved_relevant,
            "recall": round(recall, 4),
        })

    mean_recall = float(np.mean(recall_scores)) if recall_scores else 0.0
    eval_results = {
        "mean_recall_at_10": round(mean_recall, 4),
        "per_query_results": per_query,
        "n_queries": len(train_data),
    }

    print(f"\n    Mean Recall@10: {eval_results['mean_recall_at_10']:.4f}")
    print("\n    Per-query results:")
    for r in eval_results["per_query_results"]:
        print(f"      Q: {r['query']}")
        print(f"         Recall@10 = {r['recall']:.4f} "
              f"({r['retrieved_relevant']}/{r['relevant']} relevant retrieved)")

    # Save evaluation results
    with open(os.path.join(OUTPUT_DIR, "train_evaluation.json"), "w") as f:
        json.dump(eval_results, f, indent=2)

    # ── Test Predictions ─────────────────────────────────────────────────────
    print("\n[3] Generating predictions on test set...")
    test_queries = load_test_data(TRAIN_FILE)
    print(f"    Found {len(test_queries)} test queries")

    rows = []
    for query in test_queries:
        print(f"\n  Query: {query[:80]}...")
        recommendations = recommender.recommend(query, top_k=10)
        for rec in recommendations:
            rows.append({
                "Query": query,
                "Assessment_url": rec["url"],
            })
            print(f"    -> {rec['name']} | {rec['url']}")

    # Save CSV in required format
    csv_df = pd.DataFrame(rows)
    csv_path = os.path.join(OUTPUT_DIR, "test_predictions.csv")
    csv_df.to_csv(csv_path, index=False)
    print(f"\n[4] Test predictions saved to: {csv_path}")
    print(f"    Total prediction rows: {len(rows)}")

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"FINAL SCORE: Mean Recall@10 = {eval_results['mean_recall_at_10']:.4f}")
    print("=" * 60)

    return eval_results, csv_path


if __name__ == "__main__":
    run_evaluation()
