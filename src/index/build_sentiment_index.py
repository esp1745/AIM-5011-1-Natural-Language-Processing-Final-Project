"""
Build a daily sentiment trend index from sentiment-labeled datasets.

This script:
- Aggregates sentiment scores by date
- Produces a Daily Sentiment Index
- Saves index files for downstream analysis and visualization
"""

import pandas as pd
from src.config.config import (
    TIME_COLUMN,
    SENTIMENT_SCORE_MAP,
    VAL_SENTIMENT_OUTPUT,
    TEST_SENTIMENT_OUTPUT,
    VAL_DAILY_INDEX_OUTPUT,
    TEST_DAILY_INDEX_OUTPUT,
)

def build_daily_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a daily sentiment index by averaging sentiment scores per day.
    """

    # Convert timestamp to datetime
    df[TIME_COLUMN] = pd.to_datetime(df[TIME_COLUMN], errors="coerce")

    # Drop rows without valid timestamps
    df = df.dropna(subset=[TIME_COLUMN]).copy()

    # Extract date safely
    df.loc[:, "date"] = df[TIME_COLUMN].dt.date

    # Aggregate sentiment scores by date
    daily_index = (
        df.groupby("date")["sentiment_score"]
        .mean()
        .reset_index(name="daily_sentiment_index")
    )

    return daily_index

def main():
    print("Building Daily Sentiment Index for validation set...")
    val_df = pd.read_csv(VAL_SENTIMENT_OUTPUT)
    val_index = build_daily_index(val_df)
    val_index.to_csv(VAL_DAILY_INDEX_OUTPUT, index=False)

    print("Building Daily Sentiment Index for test set...")
    test_df = pd.read_csv(TEST_SENTIMENT_OUTPUT)
    test_index = build_daily_index(test_df)
    test_index.to_csv(TEST_DAILY_INDEX_OUTPUT, index=False)

    print("Daily Sentiment Index files created successfully.")

if __name__ == "__main__":
    main()
