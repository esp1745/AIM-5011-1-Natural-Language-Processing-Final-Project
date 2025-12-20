"""
Build daily sentiment trend indices for multiple sentiment methods.

This script:
- Reads multi-method sentiment outputs
- Aggregates sentiment scores by date
- Produces a long-format sentiment index for comparison
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

import pandas as pd

from src.config.config import (
    OUTPUT_DIR,
    TIME_COLUMN,
)

METHOD_SCORE_COLUMNS = {
    "finbert": "score_finbert",
    "roberta": "score_roberta",
    "vader": "score_vader",
    "textblob": "score_textblob",
}

def build_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build daily sentiment indices for all methods.
    """
    df[TIME_COLUMN] = pd.to_datetime(df[TIME_COLUMN], errors="coerce")
    df = df.dropna(subset=[TIME_COLUMN]).copy()
    df.loc[:, "date"] = df[TIME_COLUMN].dt.date

    all_indices = []

    for method, score_col in METHOD_SCORE_COLUMNS.items():
        daily = (
            df.groupby("date")[score_col]
            .mean()
            .reset_index(name="daily_sentiment_index")
        )
        daily["method"] = method
        all_indices.append(daily)

    return pd.concat(all_indices, ignore_index=True)

def main():
    print("Building multi-method sentiment indices...")

    val_path = OUTPUT_DIR / "val_with_sentiment_multi.csv"
    test_path = OUTPUT_DIR / "test_with_sentiment_multi.csv"

    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    val_index = build_index(val_df)
    test_index = build_index(test_df)

    val_out = OUTPUT_DIR / "daily_sentiment_index_val_multi.csv"
    test_out = OUTPUT_DIR / "daily_sentiment_index_test_multi.csv"

    val_index.to_csv(val_out, index=False)
    test_index.to_csv(test_out, index=False)

    print(f"Saved {val_out}")
    print(f"Saved {test_out}")
    print("Multi-method sentiment indices created successfully.")

if __name__ == "__main__":
    main()