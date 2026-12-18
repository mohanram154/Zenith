"""
Bayes-Optimal Expected-Cost Decision Engine.
Minimizes expected clinical cost under the asymmetric 20x missed-emergency penalty.
"""
from typing import List, Tuple
import numpy as np
from config import COSTS

ACTIONS = ["1", "2", "3", "4", "5", "ABSTAIN"]


def build_cost_matrix() -> np.ndarray:
    """
    Rows = true state: [L1, L2, L3, L4, L5, UNASSESSABLE]
    Cols = predicted action: [1, 2, 3, 4, 5, ABSTAIN]
    """
    C = np.zeros((6, 6), dtype=float)
    for t_idx in range(5):
        t = t_idx + 1
        is_emg = t in (1, 2)
        for p_idx in range(5):
            p = p_idx + 1
            if is_emg:
                C[t_idx, p_idx] = 0.0 if p in (1, 2) else COSTS["missed_emergency"]
            else:
                if p > t:
                    C[t_idx, p_idx] = COSTS["under_triage_mult"] * (p - t)
                elif p < t:
                    C[t_idx, p_idx] = min(
                        COSTS["over_triage_cap"], COSTS["over_triage_mult"] * (t - p)
                    )
                else:
                    C[t_idx, p_idx] = 0.0
        C[t_idx, 5] = (
            COSTS["abstain_unassessable_or_emg"] if is_emg else COSTS["abstain_other"]
        )

    # True state = UNASSESSABLE: ABSTAIN costs 0; guessing risks clinical error
    C[5, :5] = 2.0
    C[5, 5] = COSTS["abstain_unassessable_or_emg"]
    return C


COST_MATRIX = build_cost_matrix()


def choose_optimal_action(
    level_probs: np.ndarray, p_unassessable: np.ndarray
) -> Tuple[List[str], np.ndarray]:
    """
    Select the action minimizing expected cost for each patient.
    """
    p_assess = (1.0 - p_unassessable)[:, None]
    joint_probs = np.hstack([level_probs * p_assess, p_unassessable[:, None]])
    expected_costs = joint_probs @ COST_MATRIX
    best_idx = np.argmin(expected_costs, axis=1)
    preds = [ACTIONS[i] for i in best_idx]
    confs = joint_probs[np.arange(len(best_idx)), best_idx]
    return preds, np.clip(confs, 0.0, 1.0)
