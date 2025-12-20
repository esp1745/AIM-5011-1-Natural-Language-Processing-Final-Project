"""
Generate plots for sentiment trend analysis.

Plots produced:
- Daily Sentiment Index over time
- Rolling sentiment trend
- Distribution of daily sentiment values
"""

import pandas as pd
import matplotlib.pyplot as plt

from src.config.config import (
    VAL_DAILY_INDEX_OUTPUT,
    TEST_DAILY_INDEX_OUTPUT,
    OUTPUT_DIR,
)

def load_index(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df

def plot_trend(df: pd.DataFrame, name: str):
    plt.figure(figsize=(10, 4))
    plt.plot(df["date"], df["daily_sentiment_index"], label="Daily Index", alpha=0.6)

    rolling = df["daily_sentiment_index"].rolling(7, min_periods=1).mean()
    plt.plot(df["date"], rolling, label="7-day Rolling Avg", linewidth=2)

    plt.axhline(0, linestyle="--", color="gray", alpha=0.6)
    plt.title(f"{name} Sentiment Trend")
    plt.xlabel("Date")
    plt.ylabel("Daily Sentiment Index")
    plt.legend()
    plt.tight_layout()

    out = OUTPUT_DIR / "figures" / f"{name.lower()}_sentiment_trend.png"
    plt.savefig(out)
    plt.close()

def plot_distribution(df: pd.DataFrame, name: str):
    plt.figure(figsize=(6, 4))
    plt.hist(df["daily_sentiment_index"], bins=20, edgecolor="black")

    plt.axvline(0, linestyle="--", color="red", label="Neutral")
    plt.title(f"{name} Sentiment Distribution")
    plt.xlabel("Daily Sentiment Index")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()

    out = OUTPUT_DIR / "figures" / f"{name.lower()}_sentiment_distribution.png"
    plt.savefig(out)
    plt.close()

def main():
    val_df = load_index(VAL_DAILY_INDEX_OUTPUT)
    test_df = load_index(TEST_DAILY_INDEX_OUTPUT)

    plot_trend(val_df, "Validation")
    plot_trend(test_df, "Test")

    plot_distribution(val_df, "Validation")
    plot_distribution(test_df, "Test")

    print("Plots saved to outputs/figures/")

if __name__ == "__main__":
    main()
