"""
Multilingual / Hinglish / Clerk-Shorthand Feature Engineering Pipeline.
Combines word + character n-gram TF-IDF with sanitized clinical vitals and demographics.
"""
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def add_meta_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    cc = out["chief_complaint"].fillna("").astype(str).str.strip()
    out["complaint_len"] = cc.str.len()
    out["complaint_words"] = cc.str.split().str.len()
    out["has_conditions"] = out["known_conditions"].fillna("").astype(str).str.strip().ne("").astype(int)
    out["has_meds"] = out["current_medications"].fillna("").astype(str).str.strip().ne("").astype(int)
    out["is_infant_3m"] = (
        (pd.to_numeric(out["age_years"], errors="coerce") == 0)
        & (pd.to_numeric(out["age_months"], errors="coerce").fillna(0) < 3)
    ).astype(int)
    return out


def combine_text(df: pd.DataFrame) -> pd.Series:
    cc = df["chief_complaint"].fillna("").astype(str)
    kc = df["known_conditions"].fillna("").astype(str)
    med = df["current_medications"].fillna("").astype(str)
    return (cc + " | cond: " + kc + " | med: " + med).str.lower()


class ClinicalFeatureExtractor:
    def __init__(self) -> None:
        self.num_cols = [
            "age_years", "age_months", "temp_c_clean", "sbp_clean",
            "dbp_clean", "hr_clean", "spo2_clean", "shock_index",
            "pulse_pressure", "valid_vitals_count", "complaint_len",
            "complaint_words", "has_conditions", "has_meds", "is_infant_3m",
        ]
        self.cat_cols = ["sex", "pregnant", "arrival_mode"]

        self.tab_ct = ColumnTransformer([
            ("num", Pipeline([
                ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                ("sc", StandardScaler()),
            ]), self.num_cols),
            ("cat", Pipeline([
                ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                ("ohe", OneHotEncoder(handle_unknown="ignore")),
            ]), self.cat_cols),
        ])
        self.word_tfidf = TfidfVectorizer(
            ngram_range=(1, 2), max_features=12000, min_df=2, sublinear_tf=True
        )
        self.char_tfidf = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), max_features=15000, min_df=3, sublinear_tf=True
        )

    def fit_transform(self, df: pd.DataFrame) -> csr_matrix:
        df_m = add_meta_features(df)
        txt = combine_text(df_m)
        X_tab = self.tab_ct.fit_transform(df_m)
        X_word = self.word_tfidf.fit_transform(txt)
        X_char = self.char_tfidf.fit_transform(txt)
        return hstack([X_tab, X_word, X_char]).tocsr()

    def transform(self, df: pd.DataFrame) -> csr_matrix:
        df_m = add_meta_features(df)
        txt = combine_text(df_m)
        X_tab = self.tab_ct.transform(df_m)
        X_word = self.word_tfidf.transform(txt)
        X_char = self.char_tfidf.transform(txt)
        return hstack([X_tab, X_word, X_char]).tocsr()
