"""
Production Inference Pipeline for H1 OPD Triage Assistant.
Combines ML probabilities -> Bayes-optimal cost decision -> Hard-Coded Section 8 Escalation.
"""
import argparse
import logging
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from config import DATA_DIR, MODEL_DIR, SUBMISSION_PATH, EMERGENCY_DEPT, RED_FLAG_THRESHOLD
from vitals import clean_vitals
from escalation import check_hard_escalation
from cost_optimizer import choose_optimal_action

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def predict_dataframe(df_raw: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    df = clean_vitals(df_raw)
    X = bundle["feature_extractor"].transform(df)

    level_probs = bundle["triage_clf"].predict_proba(X)
    p_unassessable = bundle["assess_clf"].predict_proba(X)[:, 1]
    dept_preds = bundle["dept_clf"].predict(X)
    rf_probs = bundle["rf_clf"].predict_proba(X)
    rf_classes = bundle["rf_mlb"].classes_

    actions, confs = choose_optimal_action(level_probs, p_unassessable)

    final_levels = []
    final_depts = []
    final_rfs = []
    final_confs = []

    for i in range(len(df)):
        row = df.iloc[i]
        lvl = actions[i]
        dept = str(dept_preds[i])
        conf = float(confs[i])

        # ML-detected red flags
        detected_rfs = [
            str(rf_classes[j]) for j in range(len(rf_classes)) if rf_probs[i, j] >= RED_FLAG_THRESHOLD
        ]

        # Mandatory Hard-Coded Escalation Layer (Primer Section 8)
        forced_lvl, _reasons, forced_rfs = check_hard_escalation(row)
        for rf in forced_rfs:
            if rf not in detected_rfs:
                detected_rfs.append(rf)

        if forced_lvl is not None:
            # Never downgrade an emergency; escalate to the more urgent level
            if lvl == "ABSTAIN" or int(lvl) > forced_lvl:
                lvl = str(forced_lvl)
                conf = max(conf, 0.99)

        # Department routing rule (Primer): EVERY Level 1 or 2 -> Emergency/Casualty
        if lvl in ("1", "2"):
            dept = EMERGENCY_DEPT
        elif lvl == "ABSTAIN":
            dept = ""

        final_levels.append(lvl)
        final_depts.append(dept)
        final_rfs.append(";".join(sorted(set(detected_rfs))))
        final_confs.append(round(conf, 4))

    return pd.DataFrame({
        "visit_id": df_raw["visit_id"].astype(str),
        "triage_level": final_levels,
        "department": final_depts,
        "red_flags": final_rfs,
        "confidence": final_confs,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate H1 OPD Triage predictions")
    parser.add_argument("--input", type=Path, default=DATA_DIR / "intake_test.csv")
    parser.add_argument("--out", type=Path, default=SUBMISSION_PATH)
    args = parser.parse_args()

    bundle = joblib.load(MODEL_DIR / "triage_bundle.joblib")
    df_in = pd.read_csv(args.input)
    log.info("Running inference on %d visits from %s...", len(df_in), args.input)

    preds = predict_dataframe(df_in, bundle)

    # Strict schema validation
    assert list(preds.columns) == ["visit_id", "triage_level", "department", "red_flags", "confidence"]
    assert len(preds) == len(df_in)
    assert preds["visit_id"].nunique() == len(df_in)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(args.out, index=False)
    log.info("Saved validated predictions to %s", args.out)


if __name__ == "__main__":
    main()
