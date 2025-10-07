# utils/elo.py
# Simple Elo implementation for pairwise choices

import math
from typing import Dict, Tuple

def expected_score(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))

def update_elo(rating_winner: float, rating_loser: float, k: float = 32.0) -> Tuple[float, float]:
    ea = expected_score(rating_winner, rating_loser)
    eb = 1 - ea
    # winner gets 1, loser gets 0
    new_winner = rating_winner + k * (1 - ea)
    new_loser = rating_loser + k * (0 - eb)
    return new_winner, new_loser

def normalize_elos(elos: Dict[int, float]) -> Dict[int, float]:
    # Optional: shift so mean ~ 1000 for nicer display
    if not elos:
        return elos
    values = list(elos.values())
    mean_val = sum(values) / len(values)
    shift = 1000 - mean_val
    return {k: v + shift for k, v in elos.items()}
