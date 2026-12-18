"""
Centralized configuration for H1 OPD Triage Assistant.
EDIT THIS FILE ONLY to adapt to on-site hackathon parameter/constraint changes.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
SUBMISSION_PATH = BASE_DIR / "submission" / "H1_predictions.csv"

# Official asymmetric cost matrix (evaluate.py)
COSTS = {
    "missed_emergency": 20.0,       # truth in {1,2}, pred in {3,4,5}
    "under_triage_mult": 2.0,       # non-emergency, pred > truth
    "over_triage_mult": 1.0,        # pred < truth (capped)
    "over_triage_cap": 4.0,
    "abstain_unassessable_or_emg": 0.0,
    "abstain_other": 1.5,
}

# Physically believable ranges for vital-sign sanitization (Primer Section 7 & 8)
VITAL_BOUNDS = {
    "temp_c_min": 30.0,
    "temp_c_max": 45.0,
    "temp_f_min": 86.0,
    "temp_f_max": 113.0,
    "sbp_min": 20.0,
    "sbp_max": 260.0,
    "dbp_min": 20.0,
    "dbp_max": 260.0,
    "hr_min": 25.0,
    "hr_max": 250.0,
    "spo2_min": 50.0,
    "spo2_max": 100.0,
}

# Hard-coded critical vital thresholds (Primer Sections 2, 3, and 8)
CRITICAL_VITALS = {
    "spo2_l1": 85.0,            # < 85% -> Level 1
    "spo2_l2": 92.0,            # < 92% -> Level 2
    "sbp_low_l1_adult": 80.0,   # < 80 mmHg (age >= 10) -> Level 1
    "sbp_low_l2_adult": 90.0,   # <= 90 mmHg (age >= 10) -> Level 2
    "sbp_high_l2_adult": 220.0, # >= 220 mmHg (age >= 16) -> Level 2
    "preg_sbp_l2": 160.0,       # >= 160 mmHg (pregnant=Y) -> Level 2
    "preg_dbp_l2": 110.0,       # >= 110 mmHg (pregnant=Y) -> Level 2
    "hr_high_l2_adult": 131.0,  # >= 131 bpm (adult) -> Level 2
    "hr_low_l2_adult": 40.0,    # <= 40 bpm (adult) -> Level 2
    "infant_fever_c": 38.0,     # >= 38.0 C (< 3 months) -> Level 2 + RF_HIGH_FEVER_INFANT
    "infant_hypo_c": 36.0,      # < 36.0 C (< 3 months) -> Level 2
}

EMERGENCY_DEPT = "Emergency/Casualty"
RANDOM_SEED = 42
RED_FLAG_THRESHOLD = 0.35
