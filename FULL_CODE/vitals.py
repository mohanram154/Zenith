"""
Clinical vital-sign sanitization and derived physiological feature engineering.
Handles common clerk entry errors: Fahrenheit-in-Celsius, BP=0/0, swapped SBP/DBP, typos.
"""
import numpy as np
import pandas as pd
from config import VITAL_BOUNDS


def clean_vitals(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with sanitized vital columns and derived clinical indicators."""
    out = df.copy()

    # 1. Temperature: detect Fahrenheit entered in Celsius column (86-113 F -> C)
    temp = pd.to_numeric(out["temp_c"], errors="coerce").astype(float)
    is_f = (temp >= VITAL_BOUNDS["temp_f_min"]) & (temp <= VITAL_BOUNDS["temp_f_max"])
    temp = np.where(is_f, (temp - 32.0) * 5.0 / 9.0, temp)
    temp = np.where(
        (temp < VITAL_BOUNDS["temp_c_min"]) | (temp > VITAL_BOUNDS["temp_c_max"]),
        np.nan,
        temp,
    )
    out["temp_c_clean"] = temp

    # 2. Blood Pressure: invalidate 0/out-of-range; auto-swap if DBP > SBP
    sbp = pd.to_numeric(out["bp_systolic"], errors="coerce").astype(float)
    dbp = pd.to_numeric(out["bp_diastolic"], errors="coerce").astype(float)
    sbp = np.where((sbp < VITAL_BOUNDS["sbp_min"]) | (sbp > VITAL_BOUNDS["sbp_max"]), np.nan, sbp)
    dbp = np.where((dbp < VITAL_BOUNDS["dbp_min"]) | (dbp > VITAL_BOUNDS["dbp_max"]), np.nan, dbp)

    swapped = (~np.isnan(sbp)) & (~np.isnan(dbp)) & (dbp > sbp)
    out["sbp_clean"] = np.where(swapped, dbp, sbp)
    out["dbp_clean"] = np.where(swapped, sbp, dbp)

    # 3. Pulse & SpO2
    hr = pd.to_numeric(out["pulse_bpm"], errors="coerce").astype(float)
    out["hr_clean"] = np.where(
        (hr < VITAL_BOUNDS["hr_min"]) | (hr > VITAL_BOUNDS["hr_max"]), np.nan, hr
    )

    spo2 = pd.to_numeric(out["spo2_pct"], errors="coerce").astype(float)
    out["spo2_clean"] = np.where(
        (spo2 < VITAL_BOUNDS["spo2_min"]) | (spo2 > VITAL_BOUNDS["spo2_max"]), np.nan, spo2
    )

    # 4. Derived clinical features
    with np.errstate(divide="ignore", invalid="ignore"):
        out["shock_index"] = np.where(out["sbp_clean"] > 0, out["hr_clean"] / out["sbp_clean"], np.nan)
    out["pulse_pressure"] = out["sbp_clean"] - out["dbp_clean"]

    bp_usable = out["sbp_clean"].notna() & out["dbp_clean"].notna()
    out["valid_vitals_count"] = (
        bp_usable.astype(int)
        + out["hr_clean"].notna().astype(int)
        + out["temp_c_clean"].notna().astype(int)
        + out["spo2_clean"].notna().astype(int)
    )
    return out
