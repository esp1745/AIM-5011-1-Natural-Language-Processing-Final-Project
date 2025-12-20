"""
Evaluate and compare sentiment trends derived from the Daily Sentiment Index.

This script:
- Loads sentiment index files
- Computes descriptive statistics
- Applies rolling averages
- Compares validation and test sentiment trends
"""

import pandas as pd
from src.config.config import (
    VAL_DAILY_INDEX_OUTPUT,
    TEST_DAILY_INDEX_OUTPUT,
)

def load_index(csv_path: str) -> pd.DataFrame:
    """
    Load a daily sentiment index CSV and ensure date formatting.
    """
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    return df

def summarize_index(df: pd.DataFrame, name: str):
    """
    Print summary statistics for a sentiment index.
    """
    print(f"\n{name} Sentiment Index Summary")
    print("-" * 40)
    print(df["daily_sentiment_index"].describe())

def add_rolling_average(df: pd.DataFrame, window: int = 7) -> pd.DataFrame:
    """
    Add a rolling average to smooth sentiment trends.
    """
    df = df.copy()
    df[f"rolling_{window}d"] = (
        df["daily_sentiment_index"]
        .rolling(window=window, min_periods=1)
        .mean()
    )
    return df

def compare_indices(val_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    Compare overall sentiment behavior between validation and test sets.
    """
    print("\nValidation vs Test Comparison")
    print("-" * 40)

    print(f"Validation mean sentiment: {val_df['daily_sentiment_index'].mean():.4f}")
    print(f"Test mean sentiment:       {test_df['daily_sentiment_index'].mean():.4f}")

    print(f"Validation volatility (std): {val_df['daily_sentiment_index'].std():.4f}")
    print(f"Test volatility (std):       {test_df['daily_sentiment_index'].std():.4f}")

def main():
    print("Loading Daily Sentiment Index files...")

    val_df = load_index(VAL_DAILY_INDEX_OUTPUT)
    test_df = load_index(TEST_DAILY_INDEX_OUTPUT)

    summarize_index(val_df, "Validation")
    summarize_index(test_df, "Test")

    val_df = add_rolling_average(val_df)
    test_df = add_rolling_average(test_df)

    compare_indices(val_df, test_df)

    print("\nTrend evaluation completed successfully.")

if __name__ == "__main__":
    main()