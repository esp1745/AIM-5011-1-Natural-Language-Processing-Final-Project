
import re
from typing import Tuple
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.pipeline import Pipeline

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w{2,}\b")
HTML_TAG_RE = re.compile(r"<.*?>")
NON_ALPHA_RE = re.compile(r"[^a-zA-Z\s]")
STOPWORDS = set(ENGLISH_STOP_WORDS)

def _basic_clean(text: str) -> str:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = text.strip().lower()
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = HTML_TAG_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    return " ".join([t for t in text.split() if t])

def _remove_stopwords(text: str) -> str:
    toks = text.split()
    toks = [t for t in toks if t not in STOPWORDS and len(t) > 1]
    return " ".join(toks)

class PreprocessTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, remove_stops: bool = True):
        self.remove_stops = remove_stops
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        cleaned = []
        for x in X:
            c = _basic_clean(x)
            if self.remove_stops:
                c = _remove_stopwords(c)
            cleaned.append(c)
        return cleaned

def build_tfidf_pipeline(
    ngram_range: Tuple[int, int] = (1,2),
    min_df: int = 3,
    max_features: int = 200000,
    use_idf: bool = True,
    sublinear_tf: bool = True,
) -> Pipeline:
    pipe = Pipeline([
        ("clean", PreprocessTransformer(remove_stops=True)),
        ("tfidf", TfidfVectorizer(
            ngram_range=ngram_range,
            min_df=min_df,
            max_features=max_features,
            use_idf=use_idf,
            sublinear_tf=sublinear_tf,
        )),
    ])
    return pipe
