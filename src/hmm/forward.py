"""Forward algorithm (scaled) - implemented from scratch with NumPy.

alpha_1(j) = pi_j * B(j, o_1)
alpha_t(j) = B(j, o_t) * sum_i alpha_{t-1}(i) * A(i, j)

To avoid underflow each alpha_t is normalised by c_t = sum_j alpha_t(j), and
log P(O | model) = sum_t log c_t. The normalised alpha_t equals the FILTERED posterior
P(S_t | o_1..o_t). Missing observations (symbol < 0) carry no evidence (emission = 1).
Note: the likelihood P(O) is NOT a next-day forecast; use predict_next() for that.
"""
import numpy as np


def emission_column(B, symbol):
    """Emission likelihood of every state for one observation (ones if missing)."""
    if symbol >= B.shape[1]:
        raise ValueError(f"Observation symbol {symbol} is outside the emission matrix")
    return np.ones(B.shape[0]) if symbol < 0 else B[:, int(symbol)]


def forward(pi, A, B, observations):
    """Return (filtered_posteriors (T,N), log_likelihood)."""
    obs = np.asarray(observations, dtype=int)
    if obs.size == 0:
        raise ValueError("Observation sequence is empty")
    T, N = len(obs), len(pi)
    alpha = np.zeros((T, N))
    log_lik = 0.0
    for t in range(T):
        predicted = pi if t == 0 else alpha[t - 1] @ A   # prior for the state at time t
        unnorm = predicted * emission_column(B, obs[t])
        c = unnorm.sum()
        if c <= 0:
            # A zero-likelihood observation has no defined conditional posterior.
            log_lik = -np.inf
            alpha[t] = predicted
        else:
            alpha[t] = unnorm / c
            if np.isfinite(log_lik):
                log_lik += np.log(c)
    return alpha, float(log_lik)


def sequence_log_likelihood(pi, A, B, observations):
    return forward(pi, A, B, observations)[1]


def multi_sequence_log_likelihood(pi, A, B, sequences):
    """Total log-likelihood of several independent observation sequences."""
    return float(sum(sequence_log_likelihood(pi, A, B, s) for s in sequences))
