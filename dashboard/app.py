import sys
from pathlib import Path
from transformers import pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

# --- Fix imports when running via Streamlit
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import plotly.express as px

from src.config.config import OUTPUT_DIR

# ----------------------------
# Page config
# ----------------------------
st.set_page_config(
    page_title="Multi-Method Sentiment Trend Dashboard",
    layout="wide"
)

st.title("Multi-Method Sentiment Analysis Dashboard")

st.markdown(
    """
This dashboard compares **four sentiment analysis methods** applied to the same
financial/product text corpus:

- **FinBERT** (finance-specific transformer)
- **RoBERTa** (transformer baseline)
- **VADER** (rule-based)
- **TextBlob** (lexicon-based)

Sentiment is modeled as **ternary** (positive / neutral / negative),
which is essential for financial domains dominated by neutral content.
"""
)

@st.cache_resource
def load_live_models():
    finbert = pipeline(
        "sentiment-analysis",
        model="ProsusAI/finbert",
        tokenizer="ProsusAI/finbert",
    )

    roberta = pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
    )

    vader = SentimentIntensityAnalyzer()

    return finbert, roberta, vader

# ----------------------------
# Load data
# ----------------------------
@st.cache_data
def load_index(path):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df

val_df = load_index(OUTPUT_DIR / "daily_sentiment_index_val_multi.csv")
test_df = load_index(OUTPUT_DIR / "daily_sentiment_index_test_multi.csv")

# ----------------------------
# Sidebar controls
# ----------------------------
st.sidebar.header("Controls")

dataset = st.sidebar.radio(
    "Dataset",
    ["Validation", "Test"]
)

df = val_df if dataset == "Validation" else test_df

methods = sorted(df["method"].unique())

selected_methods = st.sidebar.multiselect(
    "Sentiment methods",
    methods,
    default=["finbert"]
)

window = st.sidebar.slider(
    "Rolling window (days)",
    min_value=3,
    max_value=21,
    value=7
)

# ----------------------------
# Filter data
# ----------------------------
df = df[df["method"].isin(selected_methods)].copy()

df["rolling"] = (
    df.groupby("method")["daily_sentiment_index"]
      .transform(lambda x: x.rolling(window, min_periods=1).mean())
)

# ----------------------------
# Trend plot
# ----------------------------
st.subheader("Daily Sentiment Index Trend")

fig = px.line(
    df,
    x="date",
    y="daily_sentiment_index",
    color="method",
    title=f"{dataset} — Daily Sentiment Index"
)

fig.add_hline(y=0, line_dash="dash", line_color="gray")

st.plotly_chart(fig, use_container_width=True)

# ----------------------------
# Rolling trend plot
# ----------------------------
st.subheader(f"Smoothed Trend ({window}-day Rolling Average)")

fig2 = px.line(
    df,
    x="date",
    y="rolling",
    color="method",
    title=f"{dataset} — Rolling Sentiment Trend"
)

fig2.add_hline(y=0, line_dash="dash", line_color="gray")

st.plotly_chart(fig2, use_container_width=True)

# ----------------------------
# Neutral dominance
# ----------------------------
st.subheader("Neutral Sentiment Dominance")

neutral_stats = (
    df.groupby("method")["daily_sentiment_index"]
      .apply(lambda x: (x == 0).mean() * 100)
      .reset_index(name="neutral_percentage")
)

st.dataframe(neutral_stats, use_container_width=True)

# ----------------------------
# Distribution plot
# ----------------------------
st.subheader("Sentiment Distribution")

fig3 = px.histogram(
    df,
    x="daily_sentiment_index",
    color="method",
    barmode="overlay",
    nbins=30,
    title="Distribution of Daily Sentiment Index Values"
)

fig3.add_vline(x=0, line_dash="dash", line_color="black")

st.plotly_chart(fig3, use_container_width=True)

st.markdown("---")
st.header("Live Text Sentiment Analysis")

user_text = st.text_area(
    "Enter a news headline, paragraph, or product review:",
    height=150
)

analyze = st.button("Analyze Sentiment")

if analyze and user_text.strip():
    finbert, roberta, vader = load_live_models()

    col1, col2, col3, col4 = st.columns(4)

    # --- FinBERT
    with col1:
        res = finbert(user_text, truncation=True, max_length=512)[0]
        label = res["label"].lower()
        score = {"positive": 1, "neutral": 0, "negative": -1}[label]
        st.metric("FinBERT", label.capitalize(), score)

    # --- RoBERTa
    with col2:
        res = roberta(user_text, truncation=True, max_length=512)[0]
        label = res["label"].lower()
        score = {"positive": 1, "neutral": 0, "negative": -1}[label]
        st.metric("RoBERTa", label.capitalize(), score)

    # --- VADER
    with col3:
        compound = vader.polarity_scores(user_text)["compound"]
        label = "positive" if compound > 0.05 else "negative" if compound < -0.05 else "neutral"
        st.metric("VADER", label.capitalize(), round(compound, 3))

    # --- TextBlob
    with col4:
        polarity = TextBlob(user_text).sentiment.polarity
        label = "positive" if polarity > 0.05 else "negative" if polarity < -0.05 else "neutral"
        st.metric("TextBlob", label.capitalize(), round(polarity, 3))
