"""Shared by training, API and app so that all three transform data identically."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW = ["transaction_date", "house_age", "market_distance_m", "stores", "latitude", "longitude"]
TARGET = "price_unit"          # 10,000 TWD per ping
SQFT_PER_PING = 35.5833
TWD_TO_NGN = 43.0              # approximate; update before use

def load_data(path="data/Real_estate_valuation_data_set.xlsx"):
    df = pd.read_excel(path).drop(columns="No")
    df.columns = RAW + [TARGET]
    return df

def ngn_per_sqft(price_unit, rate=TWD_TO_NGN):
    return price_unit * 10_000 / SQFT_PER_PING * rate

class Engineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.centre_ = X[["latitude", "longitude"]].median()
        return self

    def transform(self, X):
        X = X.copy()
        d = X["market_distance_m"]
        X["log_market_distance"] = np.log1p(d)
        X["stores_per_km"] = X["stores"] / (1 + d / 1000)
        X["km_from_centre"] = 111 * np.hypot(
            X["latitude"] - self.centre_["latitude"],
            (X["longitude"] - self.centre_["longitude"]) * np.cos(np.radians(25)))
        X["age_band"] = pd.cut(X["house_age"], [-np.inf, 5, 20, np.inf],
                               labels=["new", "mid", "old"]).astype(object)
        return X.drop(columns="market_distance_m")   # replaced by its log

class VIFSelector(BaseEstimator, TransformerMixin):
    """Drops the worst feature until every variance inflation factor is <= threshold."""
    def __init__(self, threshold=10.0):
        self.threshold = threshold

    def fit(self, X, y=None):
        keep = list(range(X.shape[1]))
        while len(keep) > 1:
            vif = np.diag(np.linalg.pinv(np.corrcoef(X[:, keep], rowvar=False)))
            if vif.max() <= self.threshold:
                break
            keep.pop(int(vif.argmax()))
        self.keep_ = keep
        return self

    def transform(self, X):
        return X[:, self.keep_]

NUMERIC = ["transaction_date", "house_age", "stores", "latitude", "longitude",
           "log_market_distance", "stores_per_km", "km_from_centre"]

def make_pipeline(model):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()), ("vif", VIFSelector())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, ["age_band"])])
    return Pipeline([("engineer", Engineer()), ("prep", prep), ("model", model)])
