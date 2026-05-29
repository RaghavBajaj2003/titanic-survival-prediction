"""src/transformers.py — Shared custom sklearn transformers."""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class DropHighCardinality(BaseEstimator, TransformerMixin):
    def __init__(self, threshold_ratio=0.50, threshold_unique=100):
        self.threshold_ratio=threshold_ratio; self.threshold_unique=threshold_unique
        self.cols_to_drop_=[]
    def fit(self, X, y=None):
        X=pd.DataFrame(X); n=len(X)
        self.cols_to_drop_=[c for c in X.columns if X[c].dtype=="object"
            and (X[c].nunique()>self.threshold_unique or X[c].nunique()/n>self.threshold_ratio)]
        return self
    def transform(self, X):
        return pd.DataFrame(X).drop(columns=self.cols_to_drop_, errors="ignore")
