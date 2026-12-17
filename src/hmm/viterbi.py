"""Viterbi decoding in log space (from scratch).

delta_1(j) = log pi_j + log B(j, o_1)
delta_t(j) = max_i [delta_{t-1}(i) + log A(i, j)] + log B(j, o_t)
psi_t(j)   = argmax_i [...]          (back-pointers)
Backtrack from argmax_j delta_T(j). Missing observations add no emission term.
"""
import numpy as np


def _safe_log(x):
    with np.errstate(divide="ignore"):
        return np.log(x)


def viterbi(pi, A, B, observations):
    """Return (best_state_path as int array, log probability of that path)."""
    obs = np.asarray(observations, dtype=int)
    if obs.size == 0:
        raise ValueError("Observation sequence is empty")
    T, N = len(obs), len(pi)
    if (obs >= B.shape[1]).any():
        raise ValueError("Observation symbol is outside the emission matrix")
    log_pi, log_A, log_B = _safe_log(pi), _safe_log(A), _safe_log(B)
    delta = np.zeros((T, N))
    psi = np.zeros((T, N), dtype=int)

    def log_emission(symbol):
        return np.zeros(N) if symbol < 0 else log_B[:, int(symbol)]

    delta[0] = log_pi + log_emission(obs[0])
    for t in range(1, T):
        scores = delta[t - 1][:, None] + log_A          # scores[i, j]
        psi[t] = np.argmax(scores, axis=0)
        delta[t] = scores[psi[t], np.arange(N)] + log_emission(obs[t])

    path = np.zeros(T, dtype=int)
    path[-1] = int(np.argmax(delta[-1]))
    for t in range(T - 2, -1, -1):                       # backtracking
        path[t] = psi[t + 1, path[t + 1]]
    return path, float(delta[-1, path[-1]])
