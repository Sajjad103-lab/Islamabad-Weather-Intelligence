"""Next-day and N-day prediction: S1 = S0 P  and  Sn = S0 P^n."""
import numpy as np


def initial_distribution(state, states):
    """One-hot vector for a known current state."""
    if state not in states:
        raise ValueError(f"Unknown state {state!r}")
    s0 = np.zeros(len(states))
    s0[states.index(state)] = 1.0
    return s0


def predict_next_day(P, s0):
    """S1 = S0 x P (row vector times matrix)."""
    s0 = np.asarray(s0, dtype=float)
    if not np.isclose(s0.sum(), 1.0):
        raise ValueError("Initial distribution must sum to 1")
    return s0 @ np.asarray(P, dtype=float)


def predict_n_days(P, s0, n):
    """Return array of shape (n, k): row d-1 is the distribution after d days (S0 P^d)."""
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("Prediction horizon n must be a positive integer")
    current = np.asarray(s0, dtype=float)
    rows = []
    for _ in range(n):
        current = predict_next_day(P, current)
        rows.append(current)
    return np.vstack(rows)


def most_probable_state(distribution, states):
    return states[int(np.argmax(distribution))]
