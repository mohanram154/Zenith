"""
Automated Safety & Regression Tests for H1 OPD Triage Assistant.
Verifies vital sanitization, Section 8 hard escalation rules, and 20x cost optimization.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vitals import clean_vitals
from escalation import check_hard_escalation
from cost_optimizer import choose_optimal_action


def test_fahrenheit_and_zero_bp_cleaning():
    df = pd.DataFrame([{
        "temp_c": 101.3, "bp_systolic": 0, "bp_diastolic": 0, "pulse_bpm": 90, "spo2_pct": 999
    }])
    cleaned = clean_vitals(df)
    assert abs(cleaned["temp_c_clean"].iloc[0] - 38.5) < 0.1
    assert pd.isna(cleaned["sbp_clean"].iloc[0])
    assert pd.isna(cleaned["spo2_clean"].iloc[0])


def test_hard_escalation_spo2_and_infant_fever():
    # Critical hypoxia -> Level 1
    row_hypox = pd.Series({"spo2_clean": 82.0, "age_years": 40})
    lvl, reasons, _ = check_hard_escalation(row_hypox)
    assert lvl == 1 and len(reasons) >= 1

    # Febrile infant < 3 months -> Level 2 + RF_HIGH_FEVER_INFANT
    row_inf = pd.Series({"temp_c_clean": 38.4, "age_years": 0, "age_months": 2})
    lvl, reasons, rfs = check_hard_escalation(row_inf)
    assert lvl == 2 and "RF_HIGH_FEVER_INFANT" in rfs


def test_cost_optimizer_prefers_emergency_when_uncertain():
    # 15% chance of Level 2, 85% chance of Level 4 -> 0.15 * 20 = 3.0 > over-triage cost 2.0
    probs = np.array([[0.0, 0.15, 0.0, 0.85, 0.0]])
    p_unassess = np.array([0.0])
    actions, _ = choose_optimal_action(probs, p_unassess)
    assert actions[0] in ("1", "2", "ABSTAIN")
