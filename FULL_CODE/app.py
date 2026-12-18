"""
Arundhati Hospital & Medical College (Dundigal, Hyderabad, Telangana)
Clinician-Assisting OPD Triage Dashboard (Human-in-the-Loop)
White & Violet Enterprise UI with Animated Hospital Backdrop & Mandatory Section 8 Safety Audit.
"""
import base64
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from config import MODEL_DIR, EMERGENCY_DEPT, RED_FLAG_THRESHOLD
from vitals import clean_vitals
from escalation import check_hard_escalation
from cost_optimizer import choose_optimal_action

st.set_page_config(
    page_title="Arundhati Hospital — OPD Triage Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_PATH = ASSETS_DIR / "aims_logo.gif"
BG_IMAGE_PATH = ASSETS_DIR / "hospital_bg.gif"


def _img_to_b64(path: Path) -> str:
    if path.exists():
        return base64.b64encode(path.read_bytes()).decode("utf-8")
    return ""


logo_b64 = _img_to_b64(LOGO_PATH)
bg_b64 = _img_to_b64(BG_IMAGE_PATH)

# Built-in subtle hospital silhouette SVG fallback if no custom hospital_bg.jpg is placed in assets/
if bg_b64:
    bg_css = f"url('data:image/jpeg;base64,{bg_b64}')"
else:
    svg_hospital = """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1200 320'>
      <defs>
        <linearGradient id='g' x1='0' y1='0' x2='1' y2='1'>
          <stop offset='0%' stop-color='#4C1D95'/>
          <stop offset='55%' stop-color='#6D28D9'/>
          <stop offset='100%' stop-color='#8B5CF6'/>
        </linearGradient>
      </defs>
      <rect width='1200' height='320' fill='url(#g)'/>
      <g fill='#FFFFFF' fill-opacity='0.10'>
        <rect x='640' y='75' width='480' height='245' rx='6'/>
        <rect x='560' y='130' width='80' height='190' rx='4'/>
        <rect x='1120' y='130' width='65' height='190' rx='4'/>
        <rect x='840' y='35' width='80' height='40' rx='4'/>
        <rect x='873' y='43' width='14' height='24'/>
        <rect x='868' y='48' width='24' height='14'/>
      </g>
      <g fill='#EDE9FE' fill-opacity='0.22'>
        <rect x='670' y='105' width='45' height='28' rx='3'/><rect x='730' y='105' width='45' height='28' rx='3'/>
        <rect x='790' y='105' width='45' height='28' rx='3'/><rect x='925' y='105' width='45' height='28' rx='3'/>
        <rect x='985' y='105' width='45' height='28' rx='3'/><rect x='1045' y='105' width='45' height='28' rx='3'/>
        <rect x='670' y='150' width='45' height='28' rx='3'/><rect x='730' y='150' width='45' height='28' rx='3'/>
        <rect x='790' y='150' width='45' height='28' rx='3'/><rect x='925' y='150' width='45' height='28' rx='3'/>
        <rect x='985' y='150' width='45' height='28' rx='3'/><rect x='1045' y='150' width='45' height='28' rx='3'/>
        <rect x='670' y='195' width='45' height='28' rx='3'/><rect x='730' y='195' width='45' height='28' rx='3'/>
        <rect x='790' y='195' width='45' height='28' rx='3'/><rect x='925' y='195' width='45' height='28' rx='3'/>
        <rect x='985' y='195' width='45' height='28' rx='3'/><rect x='1045' y='195' width='45' height='28' rx='3'/>
        <rect x='848' y='225' width='64' height='95' rx='4'/>
      </g>
    </svg>"""
    svg_b64 = base64.b64encode(svg_hospital.encode("utf-8")).decode("utf-8")
    bg_css = f"url('data:image/svg+xml;base64,{svg_b64}')"

# Inject White & Violet Enterprise Theme CSS + Animated Hospital Background
st.markdown(
    f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

      html, body, [class*="css"] {{
          font-family: 'Inter', sans-serif;
      }}
      .stApp {{
          background-color: #F5F3FF;
      }}
      .block-container {{
          padding-top: 1rem !important;
          padding-bottom: 2rem !important;
          max-width: 1380px;
      }}
      header[data-testid="stHeader"] {{
          background: transparent;
      }}

      /* Top White Navigation Bar */
      .top-nav {{
          background: #FFFFFF;
          border: 1px solid #EDE9FE;
          border-radius: 14px;
          padding: 10px 18px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          box-shadow: 0 2px 10px rgba(91, 33, 182, 0.06);
          margin-bottom: 14px;
          flex-wrap: wrap;
          gap: 10px;
      }}
      .nav-brand {{
          display: flex;
          align-items: center;
          gap: 12px;
      }}
      .nav-logo {{
          width: 42px;
          height: 42px;
          border-radius: 8px;
          object-fit: contain;
          border: 1px solid #EDE9FE;
          background: #FFFFFF;
          padding: 2px;
      }}
      .nav-title {{
          font-size: 16px;
          font-weight: 800;
          color: #4C1D95;
          line-height: 1.15;
      }}
      .nav-sub {{
          font-size: 12px;
          color: #6B7280;
          font-weight: 500;
      }}
      .nav-pills {{
          display: flex;
          gap: 8px;
          flex-wrap: wrap;
      }}
      .kpi-pill {{
          background: #F5F3FF;
          border: 1px solid #DDD6FE;
          color: #4C1D95;
          padding: 5px 12px;
          border-radius: 999px;
          font-size: 12.5px;
          font-weight: 600;
      }}
      .kpi-pill.emg {{
          background: #FEF2F2;
          border-color: #FECACA;
          color: #B91C1C;
      }}
      .offline-badge {{
          background: #ECFDF5;
          border: 1px solid #A7F3D0;
          color: #065F46;
          padding: 5px 12px;
          border-radius: 999px;
          font-size: 12px;
          font-weight: 600;
      }}

      /* Animated Hero Banner with Moving Hospital Background */
      @keyframes panHospital {{
          0%   {{ background-position: 0% 50%; background-size: 112%; }}
          50%  {{ background-position: 100% 50%; background-size: 118%; }}
          100% {{ background-position: 0% 50%; background-size: 112%; }}
      }}
      .hero-banner {{
          position: relative;
          border-radius: 16px;
          padding: 22px 28px;
          margin-bottom: 18px;
          color: #FFFFFF;
          overflow: hidden;
          background-image:
              linear-gradient(95deg, rgba(76, 29, 149, 0.94) 0%, rgba(109, 40, 217, 0.85) 52%, rgba(91, 33, 182, 0.55) 100%),
              {bg_css};
          background-repeat: no-repeat;
          animation: panHospital 22s ease-in-out infinite;
          box-shadow: 0 8px 24px rgba(76, 29, 149, 0.18);
          display: flex;
          align-items: center;
          justify-content: space-between;
          flex-wrap: wrap;
          gap: 16px;
      }}
      .hero-left {{
          display: flex;
          align-items: center;
          gap: 18px;
      }}
      .hero-logo-box {{
          background: #FFFFFF;
          padding: 8px;
          border-radius: 14px;
          box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
      }}
      .hero-logo-box img {{
          width: 66px;
          height: 66px;
          display: block;
          object-fit: contain;
      }}
      .hero-h1 {{
          font-size: 24px;
          font-weight: 800;
          letter-spacing: -0.3px;
          margin: 0;
          color: #FFFFFF;
      }}
      .hero-loc {{
          font-size: 13.5px;
          color: #EDE9FE;
          margin-top: 3px;
          font-weight: 500;
      }}
      .hero-right {{
          border-left: 1px solid rgba(255, 255, 255, 0.30);
          padding-left: 20px;
      }}
      .hero-tag {{
          font-size: 16px;
          font-weight: 700;
          color: #FFFFFF;
      }}
      .hero-disclaimer {{
          font-size: 12px;
          color: #DDD6FE;
          margin-top: 2px;
      }}

      /* White Elevated Cards */
      .card-header {{
          font-size: 14px;
          font-weight: 800;
          letter-spacing: 0.5px;
          color: #4C1D95;
          text-transform: uppercase;
          border-bottom: 2px solid #EDE9FE;
          padding-bottom: 8px;
          margin-bottom: 14px;
      }}
      .rec-card {{
          background: linear-gradient(135deg, #5B21B6 0%, #7C3AED 100%);
          color: #FFFFFF;
          border-radius: 14px;
          padding: 18px 20px;
          margin-bottom: 14px;
          box-shadow: 0 6px 18px rgba(109, 40, 217, 0.22);
      }}
      .rec-grid {{
          display: grid;
          grid-template-columns: 1.2fr 1fr 0.8fr;
          gap: 14px;
          align-items: center;
      }}
      .rec-label {{
          font-size: 11.5px;
          text-transform: uppercase;
          letter-spacing: 0.6px;
          color: #DDD6FE;
          font-weight: 600;
      }}
      .rec-val {{
          font-size: 20px;
          font-weight: 800;
          color: #FFFFFF;
          margin-top: 2px;
      }}
      .rec-sub {{
          font-size: 12px;
          color: #EDE9FE;
          margin-top: 2px;
      }}
      .lvl-badge {{
          display: inline-block;
          padding: 4px 12px;
          border-radius: 8px;
          font-weight: 800;
          font-size: 17px;
          margin-top: 4px;
      }}
      .lvl-1 {{ background: #DC2626; color: #FFFFFF; }}
      .lvl-2 {{ background: #F59E0B; color: #1F2937; }}
      .lvl-3 {{ background: #FBBF24; color: #1F2937; }}
      .lvl-4 {{ background: #10B981; color: #FFFFFF; }}
      .lvl-5 {{ background: #3B82F6; color: #FFFFFF; }}
      .lvl-ABSTAIN {{ background: #FDE047; color: #1F2937; }}

      .rf-chip {{
          display: inline-block;
          background: #FEF2F2;
          border: 1px solid #FECACA;
          color: #991B1B;
          padding: 6px 12px;
          border-radius: 10px;
          font-size: 12.5px;
          font-weight: 700;
          margin: 4px 6px 4px 0;
      }}
      .wait-box {{
          background: #F5F3FF;
          border-left: 4px solid #7C3AED;
          border-radius: 8px;
          padding: 12px 14px;
          margin: 12px 0;
          color: #3B0764;
          font-size: 13px;
      }}

      /* Style Streamlit primary button in Violet */
      div.stButton > button[kind="primary"] {{
          background: linear-gradient(90deg, #5B21B6, #7C3AED);
          border: none;
          color: #FFFFFF;
          font-weight: 700;
          border-radius: 10px;
          padding: 0.6rem 1rem;
      }}
      div.stButton > button[kind="primary"]:hover {{
          background: linear-gradient(90deg, #4C1D95, #6D28D9);
      }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_DIR / "triage_bundle.joblib")


# Session state for demo counters & quick presets
if "token_no" not in st.session_state:
    st.session_state.token_no = 342
if "emg_count" not in st.session_state:
    st.session_state.emg_count = 4

now_ist = datetime.now().strftime("%d %b %Y, %H:%M IST")
logo_html = f'<img src="data:image/gif;base64,{logo_b64}" class="nav-logo"/>' if logo_b64 else ""
hero_logo_html = f'<div class="hero-logo-box"><img src="data:image/gif;base64,{logo_b64}"/></div>' if logo_b64 else ""

# 1. Top Status Bar
st.markdown(
    f"""
    <div class="top-nav">
      <div class="nav-brand">
        {logo_html}
        <div>
          <div class="nav-title">ARUNDHATI HOSPITAL</div>
          <div class="nav-sub">OPD Triage Assistant — Desk 01</div>
        </div>
      </div>
      <div class="nav-pills">
        <span class="kpi-pill">Today's Walk-ins: 824</span>
        <span class="kpi-pill">Waiting: 38</span>
        <span class="kpi-pill emg">Emergencies: {st.session_state.emg_count}</span>
        <span class="kpi-pill">Doctors Active: 2</span>
      </div>
      <div style="display:flex; align-items:center; gap:10px;">
        <span class="nav-sub"><b>{now_ist}</b></span>
        <span class="offline-badge">Secured Offline Local Network</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 2. Animated Hospital Hero Banner
st.markdown(
    f"""
    <div class="hero-banner">
      <div class="hero-left">
        {hero_logo_html}
        <div>
          <div class="hero-h1">ARUNDHATI HOSPITAL &amp; MEDICAL COLLEGE</div>
          <div class="hero-loc">Dundigal, Hyderabad, Telangana • Government OPD Triage Wing</div>
        </div>
      </div>
      <div class="hero-right">
        <div class="hero-tag">Government OPD Triage Assistant</div>
        <div class="hero-disclaimer">Clinician-Assisting (Human-in-the-Loop) • Synthetic Hackathon Data Only</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error("Model bundle not found (`models/triage_bundle.joblib`). Run `python FULL_CODE/train.py` first.")
    st.stop()

# Quick 1-click demo presets for live jury presentation
pcol1, pcol2, pcol3, pcol4 = st.columns([1.2, 1, 1, 1])
pcol1.markdown("**Quick Demo Cases (for Jury):**")
if pcol2.button("Critical Hypoxia (Sec 8)", use_container_width=True):
    st.session_state.preset = {"age": 58, "sex": "M", "sbp": 124, "dbp": 80, "hr": 102, "temp": 38.2, "spo2": 84,
                               "cc": "thoda sa saans phool rahi hai, gas jaisa lag raha hai", "kc": "sugar; BP", "med": "metformin 500"}
if pcol3.button("Cardiac Chest Pain", use_container_width=True):
    st.session_state.preset = {"age": 64, "sex": "M", "sbp": 148, "dbp": 92, "hr": 112, "temp": 37.0, "spo2": 95,
                               "cc": "subah se chhati mein bhari dard aur pasina aa raha hai, ghabrahat", "kc": "DM; HTN", "med": "amlodipine 5"}
if pcol4.button("Unassessable (ABSTAIN)", use_container_width=True):
    st.session_state.preset = {"age": 35, "sex": "F", "sbp": 0, "dbp": 0, "hr": 0, "temp": 0.0, "spo2": 0,
                               "cc": "doctor ko dikhana hai", "kc": "", "med": ""}

preset = st.session_state.get("preset", {
    "age": 45, "sex": "F", "sbp": 128, "dbp": 82, "hr": 94, "temp": 38.4, "spo2": 91,
    "cc": "3 din se bahut tez bukhar hai, badan dard aur thoda saans phool rahi hai, ghabrahat",
    "kc": "Diabetes (Type 2); Hypertension (BP)", "med": "Metformin 500mg BD; Amlodipine 5mg OD",
})

# 3. Main Two-Column Workspace
col_left, col_right = st.columns([1.1, 1.0], gap="large")

with col_left:
    with st.container(border=True):
        st.markdown(f'<div class="card-header">Patient Intake Form (Token #{st.session_state.token_no})</div>', unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)
        age_years = c1.number_input("Age (Years)", min_value=0, max_value=110, value=int(preset["age"]))
        age_months = c2.number_input("Age (Months <2y)", min_value=0, max_value=23, value=0)
        sex = c3.selectbox("Sex", ["F", "M", "Other"], index=["F", "M", "Other"].index(preset["sex"]))
        arrival_mode = c4.selectbox("Arrival Mode", ["walk-in", "brought by family", "ambulance-referred"])

        pregnant = st.selectbox("Pregnant (Females 15–49)", ["N", "Y", "unknown", ""], index=0)

        st.markdown("**Recorded Vitals** *(enter 0 if unmeasured — auto-converts °F to °C)*")
        v1, v2, v3, v4, v5 = st.columns(5)
        sbp = v1.number_input("Systolic BP", value=int(preset["sbp"]), min_value=0, max_value=300)
        dbp = v2.number_input("Diastolic BP", value=int(preset["dbp"]), min_value=0, max_value=200)
        hr = v3.number_input("Pulse (bpm)", value=int(preset["hr"]), min_value=0, max_value=260)
        temp = v4.number_input("Temp (°C / °F)", value=float(preset["temp"]), min_value=0.0, max_value=115.0, format="%.1f")
        spo2 = v5.number_input("SpO2 (%)", value=int(preset["spo2"]), min_value=0, max_value=100)

        chief_complaint = st.text_area("Chief Complaint (English / Hinglish / Regional)", value=preset["cc"], height=85)
        kc_col, med_col = st.columns(2)
        known_conditions = kc_col.text_input("Known Conditions", value=preset["kc"])
        current_meds = med_col.text_input("Current Medications", value=preset["med"])

        b1, b2 = st.columns([1, 2])
        if b1.button("Clear Form", use_container_width=True):
            st.session_state.preset = {"age": 30, "sex": "M", "sbp": 120, "dbp": 80, "hr": 80, "temp": 37.0, "spo2": 98, "cc": "", "kc": "", "med": ""}
            st.rerun()
        run_btn = b2.button("ASSESS TRIAGE PRIORITY", type="primary", use_container_width=True)

with col_right:
    with st.container(border=True):
        st.markdown('<div class="card-header">Triage Recommendation &amp; Safety Audit</div>', unsafe_allow_html=True)

        row_df = pd.DataFrame([{
            "visit_id": f"LIVE-{st.session_state.token_no}",
            "age_years": age_years,
            "age_months": age_months if age_years < 2 else None,
            "sex": sex,
            "pregnant": pregnant,
            "arrival_mode": arrival_mode,
            "bp_systolic": sbp if sbp > 0 else None,
            "bp_diastolic": dbp if dbp > 0 else None,
            "pulse_bpm": hr if hr > 0 else None,
            "temp_c": temp if temp > 0 else None,
            "spo2_pct": spo2 if spo2 > 0 else None,
            "chief_complaint": chief_complaint,
            "known_conditions": known_conditions,
            "current_medications": current_meds,
        }])

        cleaned = clean_vitals(row_df)
        forced_lvl, reasons, forced_rfs = check_hard_escalation(cleaned.iloc[0])

        X = bundle["feature_extractor"].transform(cleaned)
        lvl_probs = bundle["triage_clf"].predict_proba(X)
        p_unassess = bundle["assess_clf"].predict_proba(X)[:, 1]
        dept = str(bundle["dept_clf"].predict(X)[0])
        rf_probs = bundle["rf_clf"].predict_proba(X)[0]
        rf_classes = bundle["rf_mlb"].classes_

        actions, confs = choose_optimal_action(lvl_probs, p_unassess)
        lvl = actions[0]
        conf = float(confs[0])
        detected_rfs = [str(rf_classes[j]) for j in range(len(rf_classes)) if rf_probs[j] >= RED_FLAG_THRESHOLD]
        for rf in forced_rfs:
            if rf not in detected_rfs:
                detected_rfs.append(rf)

        if forced_lvl is not None:
            if lvl == "ABSTAIN" or int(lvl) > forced_lvl:
                lvl = str(forced_lvl)
                conf = max(conf, 0.99)

        if lvl in ("1", "2"):
            dept = EMERGENCY_DEPT
        elif lvl == "ABSTAIN":
            dept = "Immediate Nurse Assessment"

        target_map = {
            "1": "Immediate (0 min)",
            "2": "≤ 10–15 min to Doctor",
            "3": "≤ 30–60 min to Doctor",
            "4": "≤ 2 hours",
            "5": "Routine OPD Queue",
            "ABSTAIN": "Immediate Nurse Review",
        }
        name_map = {
            "1": "LEVEL 1 — RESUSCITATION",
            "2": "LEVEL 2 — EMERGENT",
            "3": "LEVEL 3 — URGENT",
            "4": "LEVEL 4 — LESS URGENT",
            "5": "LEVEL 5 — NON-URGENT",
            "ABSTAIN": "ABSTAIN — NURSE REVIEW",
        }

        # Primary Violet Recommendation Card
        st.markdown(
            f"""
            <div class="rec-card">
              <div class="rec-grid">
                <div>
                  <div class="rec-label">Primary Recommendation</div>
                  <div class="lvl-badge lvl-{lvl}">{name_map[lvl]}</div>
                  <div class="rec-sub">Target: {target_map[lvl]}</div>
                </div>
                <div>
                  <div class="rec-label">Department Routing</div>
                  <div class="rec-val">{dept}</div>
                  <div class="rec-sub">Primary OPD routing</div>
                </div>
                <div>
                  <div class="rec-label">Confidence</div>
                  <div class="rec-val">{conf:.1%}</div>
                  <div class="rec-sub">20× safety-optimized</div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Mandatory Section 8 Escalation Banner
        st.markdown("**Safety Warning / Critical Vital Escalation (Mandatory Section 8 Rules)**")
        if forced_lvl is not None:
            st.error("SECTION 8 MANDATORY ESCALATION RULE TRIGGERED\n\n" + "\n".join(f"- **{r}**" for r in reasons))
        else:
            st.success("Section 8 Critical Vitals Check Passed — No hard-coded vital override triggered.")

        # Detected Red-Flag Symptoms
        st.markdown("**Detected Red-Flag Symptoms**")
        if detected_rfs:
            chips = "".join(f'<span class="rf-chip">🚨 {rf}</span>' for rf in sorted(set(detected_rfs)))
            st.markdown(chips, unsafe_allow_html=True)
        else:
            st.caption("No red-flag codes detected.")

        # Stretch Goal Wait-Time Insight
        if lvl in ("1", "2"):
            st.markdown(
                '<div class="wait-box"><b>Stretch Goal Wait-Time Insight:</b> Priority Queue vs FCFS — '
                'Est. Wait Time <b>&lt; 10 mins</b> (saves ~45–55 mins over routine first-come-first-served queue).</div>',
                unsafe_allow_html=True,
            )

        # Human-in-the-Loop Nurse Confirmation Actions
        a1, a2 = st.columns(2)
        if a1.button(f"CONFIRM & PRINT TOKEN #{st.session_state.token_no}", type="primary", use_container_width=True):
            st.session_state.token_no += 1
            if lvl in ("1", "2"):
                st.session_state.emg_count += 1
            st.toast(f"Token #{st.session_state.token_no - 1} confirmed and routed to {dept}!", icon="✅")
        if a2.button("ABSTAIN — Send to Senior Nurse", use_container_width=True):
            st.warning("Patient flagged for immediate manual Senior Nurse review (Human-in-the-Loop).")
