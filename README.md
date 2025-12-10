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
