"""Pure mastery-update math shared by adaptive.py and mastery.py."""
from __future__ import annotations


def update_mastery(m: float, score01: float, difficulty_idx: int, lr_base: float = 0.18) -> float:
    """Difficulty-weighted exponential update.  Strong answers on hard questions raise mastery more;
    weak answers on easy questions lower it more."""
    if score01 >= m:
        lr = lr_base * (0.7 + 0.3 * difficulty_idx)           # harder question -> bigger gain
    else:
        lr = lr_base * (1.3 - 0.2 * difficulty_idx)           # easier question -> bigger loss
    return float(min(1.0, max(0.0, m + lr * (score01 - m))))
