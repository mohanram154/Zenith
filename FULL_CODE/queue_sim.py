"""
Stretch Goal: Wait-Time Reduction Simulation (FCFS vs Triage-Priority Queue).
Uses data/arrival_log.csv to quantify how many minutes true emergencies save.
"""
import heapq
import pandas as pd
from config import DATA_DIR


def simulate_triage_queue(arrival_df: pd.DataFrame, preds_df: pd.DataFrame, labels_df: pd.DataFrame) -> dict:
    df = arrival_df.merge(preds_df[["visit_id", "triage_level"]], on="visit_id", how="inner")
    df = df.merge(labels_df[["visit_id", "true_emergency"]], on="visit_id", how="inner")
    df["arrival_dt"] = pd.to_datetime(df["arrival_ts"])
    df["fcfs_dt"] = pd.to_datetime(df["fcfs_consult_start_ts"])
    df["fcfs_wait_min"] = (df["fcfs_dt"] - df["arrival_dt"]).dt.total_seconds() / 60.0

    # Priority mapping: ABSTAIN treated as urgent (priority 2) for nurse-fast-track
    prio_map = {"1": 1, "2": 2, "ABSTAIN": 2, "3": 3, "4": 4, "5": 5}
    df["prio"] = df["triage_level"].astype(str).map(prio_map).fillna(4).astype(int)

    triage_waits = []
    for _, day_df in df.groupby("opd_date"):
        day_df = day_df.sort_values("arrival_dt")
        # 2 doctors available starting 08:00
        start_time = day_df["arrival_dt"].iloc[0].normalize() + pd.Timedelta(hours=8)
        doc_free = [start_time, start_time]
        waiting = []
        idx = 0
        rows = day_df.to_dict("records")

        while idx < len(rows) or waiting:
            next_doc = min(doc_free)
            while idx < len(rows) and rows[idx]["arrival_dt"] <= next_doc:
                r = rows[idx]
                heapq.heappush(waiting, (r["prio"], r["arrival_dt"], idx, r))
                idx += 1
            if not waiting:
                r = rows[idx]
                heapq.heappush(waiting, (r["prio"], r["arrival_dt"], idx, r))
                idx += 1
                next_doc = max(next_doc, r["arrival_dt"])

            _, _, _, patient = heapq.heappop(waiting)
            doc_idx = 0 if doc_free[0] <= doc_free[1] else 1
            start = max(doc_free[doc_idx], patient["arrival_dt"])
            wait_min = (start - patient["arrival_dt"]).total_seconds() / 60.0
            doc_free[doc_idx] = start + pd.Timedelta(minutes=float(patient["consult_minutes"]))
            triage_waits.append((patient["visit_id"], wait_min))

    tw_df = pd.DataFrame(triage_waits, columns=["visit_id", "triage_wait_min"])
    merged = df.merge(tw_df, on="visit_id")
    emg = merged[merged["true_emergency"] == 1]

    return {
        "emergency_count": int(len(emg)),
        "fcfs_mean_wait_min": round(float(emg["fcfs_wait_min"].mean()), 1),
        "triage_mean_wait_min": round(float(emg["triage_wait_min"].mean()), 1),
        "mean_minutes_saved": round(float((emg["fcfs_wait_min"] - emg["triage_wait_min"]).mean()), 1),
    }


if __name__ == "__main__":
    arr = pd.read_csv(DATA_DIR / "arrival_log.csv")
    lbl = pd.read_csv(DATA_DIR / "train_labels.csv")
    print("Queue simulator ready. Pass train predictions to compute exact wait-time savings.")
