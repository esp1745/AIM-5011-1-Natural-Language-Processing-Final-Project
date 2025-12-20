"""
Apply multiple sentiment analysis methods to the dataset and compare them.

Methods:
1. FinBERT (finance transformer)
2. Financial RoBERTa (finance transformer)
3. VADER (rule-based)
4. TextBlob (lexicon-based)
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

import pandas as pd
import torch
from transformers import pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

from src.config.config import (
    VAL_CSV_PATH,
    TEST_CSV_PATH,
    TEXT_COLUMN,
    OUTPUT_DIR,
)

def load_models():
    print("Loading sentiment models...")

    finbert = pipeline(
        "sentiment-analysis",
        model="ProsusAI/finbert",
        tokenizer="ProsusAI/finbert",
    )

    roberta_fin = pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
    )

    vader = SentimentIntensityAnalyzer()

    return finbert, roberta_fin, vader

def label_from_score(score, threshold=0.05):
    if score > threshold:
        return "positive", 1
    elif score < -threshold:
        return "negative", -1
    else:
        return "neutral", 0

def chunked(iterable, size):
    for i in range(0, len(iterable), size):
        yield iterable[i:i + size]


def apply_all_methods(df, finbert, roberta_fin, vader, chunk_size=64):
    texts = df[TEXT_COLUMN].astype(str).tolist()

    finbert_labels = []
    finbert_scores = []

    roberta_labels = []
    roberta_scores = []

    vader_labels = []
    vader_scores_out = []

    textblob_labels = []
    textblob_scores_out = []

    print(f"Processing {len(texts)} texts in chunks of {chunk_size}...")

    for i, chunk in enumerate(chunked(texts, chunk_size), start=1):
        print(f"  Chunk {i}")

        # --- FinBERT
        fb = finbert(chunk, truncation=True, max_length=512)
        finbert_labels.extend([r["label"].lower() for r in fb])
        finbert_scores.extend(
            [{"positive": 1, "neutral": 0, "negative": -1}[r["label"].lower()] for r in fb]
        )

        # --- RoBERTa
        rb = roberta_fin(chunk, truncation=True, max_length=512)
        roberta_labels.extend([r["label"].lower() for r in rb])
        roberta_scores.extend(
            [{"positive": 1, "neutral": 0, "negative": -1}[r["label"].lower()] for r in rb]
        )

        # --- VADER
        for t in chunk:
            vs = vader.polarity_scores(t)["compound"]
            l, s = label_from_score(vs)
            vader_labels.append(l)
            vader_scores_out.append(s)

        # --- TextBlob
        for t in chunk:
            ts = TextBlob(t).sentiment.polarity
            l, s = label_from_score(ts)
            textblob_labels.append(l)
            textblob_scores_out.append(s)

    df["label_finbert"] = finbert_labels
    df["score_finbert"] = finbert_scores

    df["label_roberta"] = roberta_labels
    df["score_roberta"] = roberta_scores

    df["label_vader"] = vader_labels
    df["score_vader"] = vader_scores_out

    df["label_textblob"] = textblob_labels
    df["score_textblob"] = textblob_scores_out

    return df

def run(path, out_name, finbert, roberta_fin, vader):
    print(f"\nStarting processing for {path.name}")
    df = pd.read_csv(path)
    df = apply_all_methods(df, finbert, roberta_fin, vader)
    out = OUTPUT_DIR / out_name
    df.to_csv(out, index=False)
    print(f"Saved {out}")


def main():
    finbert, roberta_fin, vader = load_models()

    run(VAL_CSV_PATH, "val_with_sentiment_multi.csv", finbert, roberta_fin, vader)
    run(TEST_CSV_PATH, "test_with_sentiment_multi.csv", finbert, roberta_fin, vader)

    print("Multi-method sentiment labeling completed.")

if __name__ == "__main__":
    main()
