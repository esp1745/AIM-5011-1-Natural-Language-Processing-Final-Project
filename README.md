### **data/**
All the datasets used for training and testing.

- `train.csv` – main training data  
- `val.csv` – validation data for tuning  
- `test.csv` – test data for evaluation  

---

### **pipilines/**
All pipeline files are stored here (cleaning + TF-IDF + model).  
- `fitted_tfidf_pipeline.joblib` – the fitted TF-IDF vectorizer  
- `model_pipeline.joblib` – combined model pipeline  
- plus other helper scripts  

---

### **clean_eda_report.json**
Auto-generated summary from the EDA (Exploratory Data Analysis).  
It includes overall sentiment stats, most common words, token counts, and a few visualizations that helped understand the data better.

---

### **common_words/**
Contains files and visuals for word frequency analysis (word clouds, top keywords, etc.).

---
### **Sentiment Analysis Project Structure/**
### **src/**
Core source code for the project.

- **sentiment/**  
  Scripts for sentiment labeling using both single-model and multi-method approaches.
  - `label_sentiment.py` – applies a single sentiment model  
  - `label_sentiment_multi.py` – applies multiple sentiment models (FinBERT, RoBERTa, VADER, TextBlob)  

- **index/**  
  Scripts for constructing daily sentiment trend indices.
  - `build_sentiment_index.py` – single-method sentiment index  
  - `build_sentiment_index_multi.py` – multi-method sentiment index in long format  

- **analysis/**  
  Scripts for evaluating sentiment trends and generating static figures used in the report.
  - `evaluate_trends.py` – descriptive statistics and trend summaries  
  - `plot_sentiment_trends_multi.py` – multi-method comparison plots  

- **config/**  
  Centralized configuration for file paths, column names, and outputs.

---

### **dashboard/**
Contains the interactive Streamlit dashboard.

- `app.py` – launches a dashboard for:
  - Comparing sentiment trends across datasets
  - Comparing multiple sentiment methods
  - Visualizing rolling sentiment trends and neutral dominance
  - Performing live sentiment analysis on user-provided text

The dashboard complements the static analysis by allowing interactive exploration of sentiment behavior.

---

### **outputs/**
Generated outputs from the sentiment pipeline and analysis.

This directory includes:
- Labeled datasets with sentiment annotations
- Daily sentiment index CSV files
- Static figures used in the final report
- Multi-method comparison plots

These files are generated programmatically and are not manually edited.