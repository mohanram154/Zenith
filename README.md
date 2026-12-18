# H1 — OPD Triage Assistant (Enterprise Modular Architecture)

Clinician-assisting, human-in-the-loop OPD triage decision support system built for **Chandrapuri District Hospital** (synthetic hackathon dataset).

> **Responsibility & Ethics Statement:** This system is strictly **clinician-assisting, not clinician-replacing**. Every recommendation includes a deterministic Section 8 critical-vitals safety override, an explicit `ABSTAIN -> Immediate Nurse Review` path for unassessable intakes, and a nurse confirmation step. Not for clinical use.

## Architecture
- `FULL_CODE/config.py`: Single source of truth for all clinical thresholds, cost weights, and paths. **Edit only this file to adapt to live on-site constraints.**
- `FULL_CODE/vitals.py`: Sanitizes dirty vitals (°F-in-°C auto-conversion, BP=0/0 handling, swapped SBP/DBP, impossible typos).
- `FULL_CODE/escalation.py`: Deterministic **Hard-Coded Critical Vitals Escalation Engine** (Primer Section 8 — SpO2, PALS paediatric hypotension, pregnancy severe HTN, adult HR, febrile infant <3m).
- `FULL_CODE/features.py`: Multilingual/Hinglish/clerk-shorthand TF-IDF (word + char_wb n-grams) + clinical tabular features.
- `FULL_CODE/cost_optimizer.py`: Bayes-optimal expected-cost decision engine optimizing the exact 20× missed-emergency penalty.
- `FULL_CODE/train.py` & `FULL_CODE/predict.py`: Reproducible training and schema-validated inference pipeline.
- `FULL_CODE/queue_sim.py`: Stretch-goal discrete-event simulation comparing FCFS vs Triage-Priority wait times.
- `FULL_CODE/app.py`: Near-instant (<1s) Streamlit nurse triage dashboard.
- `FULL_CODE/tests/test_safety.py`: Automated `pytest` safety test suite.

## Setup & Usage
1. Place the official dataset files inside `data/` (`intake_train.csv`, `train_labels.csv`, `intake_test.csv`, `red_flag_codes.csv`, `departments.csv`, `arrival_log.csv`).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run safety unit tests:
   ```bash
   pytest FULL_CODE/tests/test_safety.py
   ```
4. Train models & generate `submission/H1_predictions.csv`:
   ```bash
   python FULL_CODE/train.py
   python FULL_CODE/predict.py --input data/intake_test.csv --out submission/H1_predictions.csv
   ```
5. Launch the Clinician-Assisting Demo UI:
   ```bash
   streamlit run FULL_CODE/app.py
   ```
