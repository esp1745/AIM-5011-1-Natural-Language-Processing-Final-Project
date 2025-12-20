"""
Generate comparison figures for multi-method sentiment analysis.

Figures produced:
1. Daily sentiment trend (all methods)
2. Rolling average trend
3. Sentiment distribution
4. Neutral dominance comparison
"""

import sys
from pathlib import Path

from src.analysis.plot_sentiment_trends import plot_distribution

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config.config import OUTPUT_DIR

FIG_DIR = OUTPUT_DIR / "figures_multi"
FIG_DIR.mkdir(exist_ok=True)

def load_index(name):
    df = pd.read_csv(OUTPUT_DIR / name)
    df["date"] = pd.to_datetime(df["date"])
    return df
def plot_daily_trend(df, label):
    plt.figure(figsize=(12, 5))

    for method in df["method"].unique():
        sub = df[df["method"] == method]
        plt.plot(sub["date"], sub["daily_sentiment_index"], label=method, alpha=0.6)

    plt.axhline(0, linestyle="--", color="black", alpha=0.7)
    plt.title(f"{label}: Daily Sentiment Index (All Methods)")
    plt.xlabel("Date")
    plt.ylabel("Daily Sentiment Index")
    plt.legend()
    plt.tight_layout()

    plt.savefig(FIG_DIR / f"{label.lower()}_daily_trend.png")
    plt.close()

def plot_rolling_trend(df, label, window=7):
    plt.figure(figsize=(12, 5))

    for method in df["method"].unique():
        sub = df[df["method"] == method].copy()
        sub["rolling"] = sub["daily_sentiment_index"].rolling(window, min_periods=1).mean()
        plt.plot(sub["date"], sub["rolling"], label=method)

    plt.axhline(0, linestyle="--", color="black", alpha=0.7)
    plt.title(f"{label}: {window}-Day Rolling Sentiment Trend")
    plt.xlabel("Date")
    plt.ylabel("Rolling Sentiment Index")
    plt.legend()
    plt.tight_layout()

    plt.savefig(FIG_DIR / f"{label.lower()}_rolling_trend.png")
    plt.close()

def plot_neutral_dominance(df, label):
    neutral_pct = (
        df.groupby("method")["daily_sentiment_index"]
        .apply(lambda x: (x == 0).mean() * 100)
        .reset_index(name="neutral_percentage")
    )

    plt.figure(figsize=(7, 4))
    sns.barplot(
        data=neutral_pct,
        x="method",
        y="neutral_percentage"
    )

    plt.title(f"{label}: Neutral Sentiment Dominance")
    plt.ylabel("Percentage of Neutral Days")
    plt.xlabel("Sentiment Method")
    plt.tight_layout()

    plt.savefig(FIG_DIR / f"{label.lower()}_neutral_dominance.png")
    plt.close()

def main():
    val_df = load_index("daily_sentiment_index_val_multi.csv")
    test_df = load_index("daily_sentiment_index_test_multi.csv")

    plot_daily_trend(val_df, "Validation")
    plot_rolling_trend(val_df, "Validation")
    plot_distribution(val_df, "Validation")
    plot_neutral_dominance(val_df, "Validation")

    plot_daily_trend(test_df, "Test")
    plot_rolling_trend(test_df, "Test")
    plot_distribution(test_df, "Test")
    plot_neutral_dominance(test_df, "Test")

    print("Multi-method figures saved to outputs/figures_multi/")

if __name__ == "__main__":
    main()