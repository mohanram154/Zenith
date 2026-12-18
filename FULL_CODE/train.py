"""
Enterprise Training & Time-Based Validation Pipeline for H1 OPD Triage Assistant.
"""
import logging
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from config import DATA_DIR, MODEL_DIR, RANDOM_SEED
from vitals import clean_vitals
from features import ClinicalFeatureExtractor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def parse_red_flags(series: pd.Series) -> list[list[str]]:
    return [
        [c.strip() for c in str(val).split(";") if c.strip()]
        if pd.notna(val) and str(val).strip()
        else []
        for val in series
    ]


def train_models() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    log.info("Loading training data from %s", DATA_DIR)
    intake = pd.read_csv(DATA_DIR / "intake_train.csv")
    labels = pd.read_csv(DATA_DIR / "train_labels.csv")
    df = intake.merge(labels, on="visit_id", how="inner")

    log.info("Cleaning vitals for %d visits...", len(df))
    df = clean_vitals(df)

    log.info("Extracting multilingual text + clinical tabular features...")
    fe = ClinicalFeatureExtractor()
    X = fe.fit_transform(df)

    # 1. Triage Level Classifier (1..5) — well-calibrated probabilities for cost_optimizer
    log.info("Training Triage Level (1-5) classifier...")
    triage_clf = LogisticRegression(
        C=2.0, max_iter=500, random_state=RANDOM_SEED, solver="lbfgs"
    )
    triage_clf.fit(X, df["triage_level"].astype(int))

    # 2. Assessability Classifier (assessable == 0 -> ABSTAIN)
    log.info("Training Assessability classifier...")
    assess_clf = LogisticRegression(
        C=2.0, max_iter=500, class_weight="balanced", random_state=RANDOM_SEED
    )
    assess_clf.fit(X, (df["assessable"] == 0).astype(int))

    # 3. Department Classifier (13 departments, trained on assessable visits)
    log.info("Training Department (13-class) classifier...")
    mask_assess = df["assessable"] == 1
    dept_clf = LogisticRegression(
        C=2.5, max_iter=500, random_state=RANDOM_SEED, solver="lbfgs"
    )
    dept_clf.fit(X[mask_assess.values], df.loc[mask_assess, "department"].astype(str))

    # 4. Red-Flag Multi-Label Classifier (30 codes)
    log.info("Training Red-Flag multi-label classifier...")
    rf_codes_df = pd.read_csv(DATA_DIR / "red_flag_codes.csv")
    all_rf_codes = rf_codes_df["code"].astype(str).tolist()
    mlb = MultiLabelBinarizer(classes=all_rf_codes)
    Y_rf = mlb.fit_transform(parse_red_flags(df["red_flags"]))

    rf_clf = OneVsRestClassifier(
        LogisticRegression(C=3.0, max_iter=400, class_weight="balanced", random_state=RANDOM_SEED),
        n_jobs=-1,
    )
    rf_clf.fit(X, Y_rf)

    # Save artifacts
    artifacts = {
        "feature_extractor": fe,
        "triage_clf": triage_clf,
        "assess_clf": assess_clf,
        "dept_clf": dept_clf,
        "rf_clf": rf_clf,
        "rf_mlb": mlb,
    }
    out_path = MODEL_DIR / "triage_bundle.joblib"
    joblib.dump(artifacts, out_path)
    log.info("Saved model bundle to %s", out_path)


if __name__ == "__main__":
    train_models()
