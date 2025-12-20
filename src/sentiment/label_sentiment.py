"""
Apply AI-based sentiment analysis to validation and test datasets.

This script:
- Loads val.csv and test.csv
- Uses a pretrained sentiment model
- Assigns sentiment labels and numeric scores
- Saves sentiment-enriched datasets to outputs/
"""

import pandas as pd
import torch
from transformers import pipeline
from src.config.config import (
    VAL_CSV_PATH,
    TEST_CSV_PATH,
    TEXT_COLUMN,
    SENTIMENT_SCORE_MAP,
    VAL_SENTIMENT_OUTPUT,
    TEST_SENTIMENT_OUTPUT,
)


def load_sentiment_model():
    """
    Load a pretrained sentiment analysis model.
    """
    return pipeline(
        task="sentiment-analysis",
        model="ProsusAI/finbert",
        tokenizer="ProsusAI/finbert",
    )

def load_dataset(csv_path: str) -> pd.DataFrame:
    """
    Load dataset and ensure required text column exists.
    """
    df = pd.read_csv(csv_path)

    if TEXT_COLUMN not in df.columns:
        raise ValueError(
            f"Required column '{TEXT_COLUMN}' not found in {csv_path}"
        )

    return df

def apply_sentiment(df: pd.DataFrame, sentiment_model) -> pd.DataFrame:
    """
    Apply sentiment analysis with truncation to handle long texts.
    """
    texts = df[TEXT_COLUMN].astype(str).tolist()

    results = sentiment_model(
        texts,
        truncation=True,       # <-- CRITICAL FIX
        max_length=512,        # <-- BERT limit
        batch_size=16          # <-- safer on MPS/CPU
    )

    df["sentiment_label"] = [r["label"].lower() for r in results]
    df["sentiment_score"] = df["sentiment_label"].map(SENTIMENT_SCORE_MAP)

    return df


def main():
    print("Loading sentiment model...")
    sentiment_model = load_sentiment_model()

    print("Processing validation dataset...")
    val_df = load_dataset(VAL_CSV_PATH)
    val_df = apply_sentiment(val_df, sentiment_model)
    val_df.to_csv(VAL_SENTIMENT_OUTPUT, index=False)

    print("Processing test dataset...")
    test_df = load_dataset(TEST_CSV_PATH)
    test_df = apply_sentiment(test_df, sentiment_model)
    test_df.to_csv(TEST_SENTIMENT_OUTPUT, index=False)

    print("Sentiment labeling completed successfully.")

if __name__ == "__main__":
    main()
