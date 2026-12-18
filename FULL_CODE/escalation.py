"""
Deterministic Hard-Coded Critical Vitals Escalation Engine (Primer Section 8).
Overrides ML predictions whenever sanitized recorded vitals cross critical clinical thresholds.
"""
from typing import List, Optional, Tuple
import pandas as pd
from config import CRITICAL_VITALS


def _is_infant_under_3m(row: pd.Series) -> bool:
    age_y = row.get("age_years")
    age_m = row.get("age_months")
    if pd.notna(age_y) and float(age_y) == 0:
        if pd.isna(age_m) or float(age_m) < 3:
            return True
    return False


def _pals_hypotension_limit(age_y: float, age_m: Optional[float]) -> float:
    """PALS systolic BP hypotension threshold for children < 10 years."""
    if age_y == 0:
        if pd.notna(age_m) and float(age_m) < 1:
            return 60.0
        return 70.0
    return 70.0 + 2.0 * age_y


def check_hard_escalation(row: pd.Series) -> Tuple[Optional[int], List[str], List[str]]:
    """
    Evaluate deterministic critical vital rules on a sanitized patient row.
    Returns:
        forced_level: 1, 2, or None (no hard override)
        reasons: human-readable audit trail for the nurse UI
        forced_red_flags: any deterministic red-flag codes triggered by vitals
    """
    level: Optional[int] = None
    reasons: List[str] = []
    forced_rfs: List[str] = []

    def escalate(new_lvl: int, msg: str) -> None:
        nonlocal level
        reasons.append(msg)
        if level is None or new_lvl < level:
            level = new_lvl

    spo2 = row.get("spo2_clean")
    sbp = row.get("sbp_clean")
    dbp = row.get("dbp_clean")
    hr = row.get("hr_clean")
    temp = row.get("temp_c_clean")
    age_y = float(row.get("age_years", 30)) if pd.notna(row.get("age_years")) else 30.0
    age_m = row.get("age_months")
    pregnant = str(row.get("pregnant", "")).strip().upper() == "Y"

    # 1. Oxygen Saturation (SpO2)
    if pd.notna(spo2):
        if spo2 < CRITICAL_VITALS["spo2_l1"]:
            escalate(1, f"CRITICAL HYPOXIA: SpO2 {spo2:.0f}% (< 85%) -> Forced Level 1")
        elif spo2 < CRITICAL_VITALS["spo2_l2"]:
            escalate(2, f"DANGER-ZONE HYPOXIA: SpO2 {spo2:.0f}% (< 92%) -> Forced Level 2")

    # 2. Blood Pressure (Adult, Paediatric PALS, and Pregnancy)
    if pd.notna(sbp):
        if age_y >= 10:
            if sbp < CRITICAL_VITALS["sbp_low_l1_adult"]:
                escalate(1, f"SEVERE HYPOTENSION (SHOCK): SBP {sbp:.0f} mmHg (< 80) -> Forced Level 1")
            elif sbp <= CRITICAL_VITALS["sbp_low_l2_adult"]:
                escalate(2, f"HYPOTENSION: SBP {sbp:.0f} mmHg (<= 90) -> Forced Level 2")
            if age_y >= 16 and sbp >= CRITICAL_VITALS["sbp_high_l2_adult"]:
                escalate(2, f"HYPERTENSIVE CRISIS: SBP {sbp:.0f} mmHg (>= 220) -> Forced Level 2")
        else:
            pals_lim = _pals_hypotension_limit(age_y, age_m)
            if sbp < pals_lim:
                escalate(1, f"PAEDIATRIC SHOCK (PALS): SBP {sbp:.0f} < {pals_lim:.0f} mmHg -> Forced Level 1")

    if pregnant:
        if (pd.notna(sbp) and sbp >= CRITICAL_VITALS["preg_sbp_l2"]) or (
            pd.notna(dbp) and dbp >= CRITICAL_VITALS["preg_dbp_l2"]
        ):
            escalate(2, f"SEVERE PREGNANCY HYPERTENSION: BP {sbp}/{dbp} (>= 160/110) -> Forced Level 2")

    # 3. Adult Heart Rate
    if pd.notna(hr) and age_y >= 16:
        if hr >= CRITICAL_VITALS["hr_high_l2_adult"]:
            escalate(2, f"SEVERE TACHYCARDIA: Pulse {hr:.0f} bpm (>= 131) -> Forced Level 2")
        elif hr <= CRITICAL_VITALS["hr_low_l2_adult"]:
            escalate(2, f"SEVERE BRADYCARDIA: Pulse {hr:.0f} bpm (<= 40) -> Forced Level 2")

    # 4. Infant < 3 months Temperature
    if _is_infant_under_3m(row) and pd.notna(temp):
        if temp >= CRITICAL_VITALS["infant_fever_c"]:
            escalate(2, f"FEBRILE INFANT (<3m): Temp {temp:.1f}°C (>= 38.0°C) -> Forced Level 2")
            forced_rfs.append("RF_HIGH_FEVER_INFANT")
        elif temp < CRITICAL_VITALS["infant_hypo_c"]:
            escalate(2, f"HYPOTHERMIC INFANT (<3m): Temp {temp:.1f}°C (< 36.0°C) -> Forced Level 2")

    return level, reasons, forced_rfs
