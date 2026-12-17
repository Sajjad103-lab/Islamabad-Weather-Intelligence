"""Transition counting and probability matrix (implemented from scratch)."""
import numpy as np
import pandas as pd

from src.config import STATES


def _is_missing(value):
    return value is None or (not isinstance(value, str) and pd.isna(value))


def count_transitions(sequence, states=STATES):
    """Count transitions between consecutive days.

    `sequence` is a list of daily states; None/NaN marks a missing day. A pair
    (today, tomorrow) is counted only if BOTH entries are valid states.
    counts[i, j] = number of times state i was followed by state j.
    """
    index = {s: i for i, s in enumerate(states)}
    counts = np.zeros((len(states), len(states)), dtype=int)
    for today, tomorrow in zip(sequence[:-1], sequence[1:]):
        if _is_missing(today) or _is_missing(tomorrow):
            continue
        if today not in index or tomorrow not in index:
            raise ValueError(f"Unknown state in sequence: {today!r} or {tomorrow!r}")
        counts[index[today], index[tomorrow]] += 1
    return counts


def counts_to_probabilities(counts, empty_row="uniform"):
    """Estimate P(i,j) = N(i,j) / sum_j N(i,j).

    A state with no outgoing transitions (row total 0) is handled explicitly:
      empty_row='uniform' -> row filled with 1/n,   'self' -> stays in same state,
      'raise'             -> ValueError.
    Returns (P, list of empty row indices).
    """
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != 2 or counts.shape[0] != counts.shape[1]:
        raise ValueError("Transition counts must be a square matrix")
    if (counts < 0).any():
        raise ValueError("Transition counts must be non-negative")
    n = counts.shape[0]
    P = np.zeros_like(counts)
    empty = []
    for i in range(n):
        total = counts[i].sum()
        if total == 0:
            empty.append(i)
            if empty_row == "uniform":
                P[i] = 1.0 / n
            elif empty_row == "self":
                P[i, i] = 1.0
            else:
                raise ValueError(f"State index {i} has no outgoing transitions")
        else:
            P[i] = counts[i] / total
    return P, empty


def validate_stochastic_matrix(P, tol=1e-9):
    """Check probabilities lie in [0,1] and every row sums to 1."""
    P = np.asarray(P, dtype=float)
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("Transition matrix must be square")
    if (P < -tol).any() or (P > 1 + tol).any():
        raise ValueError("Probabilities must be in [0, 1]")
    if not np.allclose(P.sum(axis=1), 1.0, atol=tol):
        raise ValueError(f"Rows must sum to 1, got {P.sum(axis=1)}")
    return True


class MarkovChain:
    """First-order Markov chain over the weather states."""

    def __init__(self, states=STATES, empty_row="uniform"):
        self.states = list(states)
        self.empty_row = empty_row
        self.counts = None
        self.P = None
        self.empty_states = []

    def fit(self, sequence):
        self.counts = count_transitions(sequence, self.states)
        self.P, empty = counts_to_probabilities(self.counts, self.empty_row)
        self.empty_states = [self.states[i] for i in empty]
        validate_stochastic_matrix(self.P)
        return self

    def state_index(self, state):
        if state not in self.states:
            raise ValueError(f"Unknown state {state!r}; expected one of {self.states}")
        return self.states.index(state)

    def count_dataframe(self):
        return pd.DataFrame(self.counts, index=self.states, columns=self.states)

    def probability_dataframe(self):
        return pd.DataFrame(self.P, index=self.states, columns=self.states)
