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

### **Dependencies**
This project uses a combination of data science, NLP, and visualization libraries.

#### Core dependencies
These are required to run the sentiment pipelines, analysis scripts, and dashboard:

- Python 3.10+
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- transformers
- torch
- plotly
- streamlit

Install core dependencies using pip:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn transformers torch plotly streamlit
```

If using conda:
conda install pandas numpy matplotlib seaborn scikit-learn plotly
pip install transformers torch streamlit

#### Optional dependencies

These are used for additional sentiment baselines and live dashboard analysis.
The project will still run without them, but related features will be disabled automatically.

1. vaderSentiment

2. textblob

Install optional dependencies with pip:
pip install vaderSentiment textblob

### Or with conda:
conda install -c conda-forge vaderSentiment textblob

### Running the Sentiment Pipeline

- To generate multi-method sentiment labels:

run: 

python src/sentiment/label_sentiment_multi.py

### This produces:

1. outputs/val_with_sentiment_multi.csv

2. outputs/test_with_sentiment_multi.csv

To generate static figures used in the report run:
 
- python src/analysis/plot_sentiment_trends_multi.py

### Figures are saved to:

- outputs/figures_multi/

### Running the Streamlit Dashboard

The interactive dashboard allows exploration of sentiment trends and live text analysis.

From the project root directory, run:

- streamlit run dashboard/app.py

### The dashboard supports:

1. Dataset selection for both validation and test

2. Multi-method sentiment comparison

3. Rolling sentiment trend visualization

4. Live sentiment analysis for user-provided text

### *** If optional dependencies are not installed, the dashboard will automatically disable the corresponding sentiment models without failing. /***

Notes on Reproducibility

1. Transformer models are downloaded automatically on first run

2. Sentiment inference is performed in batches for stability

3. Neutral sentiment is preserved as a first-class category

4. The project is designed to run on CPU, GPU, or Apple Silicon (MPS)
