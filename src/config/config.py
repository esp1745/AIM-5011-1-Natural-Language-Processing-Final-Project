"""
Central configuration file for the Sentiment Trend Index project.

This file defines:
- File paths
- Column names
- Output locations

No processing logic should live here.
"""
from pathlib import Path
# Project root directory
ROOT_DIR = Path(__file__).resolve().parents[2]
# Input CSV files (existing)
VAL_CSV_PATH = ROOT_DIR / "val.csv"
TEST_CSV_PATH = ROOT_DIR / "test.csv"
# Output directory for generated files
OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
# Text column used for sentiment analysis
TEXT_COLUMN = "text_clean"
# Timestamp column (used for building trend index if available)
TIME_COLUMN = "timestamp"
# Sentiment score mapping
SENTIMENT_SCORE_MAP = {
    "negative": -1,
    "neutral": 0,
    "positive": 1
}
# Sentiment-labeled outputs
VAL_SENTIMENT_OUTPUT = OUTPUT_DIR / "val_with_sentiment.csv"
TEST_SENTIMENT_OUTPUT = OUTPUT_DIR / "test_with_sentiment.csv"

# Daily sentiment index outputs
VAL_DAILY_INDEX_OUTPUT = OUTPUT_DIR / "daily_sentiment_index_val.csv"
TEST_DAILY_INDEX_OUTPUT = OUTPUT_DIR / "daily_sentiment_index_test.csv"