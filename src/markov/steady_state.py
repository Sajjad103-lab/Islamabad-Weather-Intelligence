"""Steady-state (stationary) distribution: solve pi P = pi by repeated multiplication."""
import numpy as np


def steady_state_distribution(P, initial=None, tol=1e-10, max_iter=100000, lazy=False):
    """Iterate pi <- pi P until the change (L1 norm) is below `tol`.

    Returns (pi, converged, iterations).

    Convergence limits:
      * A chain with several closed classes (reducible) has no unique pi; the result depends
        on `initial`.
      * A periodic chain (e.g. S->C->S->C) makes pi oscillate, so the loop reaches max_iter
        and `converged` is False. Setting lazy=True uses (P + I)/2, which has the SAME
        stationary distribution but is aperiodic, so iteration converges.
    """
    P = np.asarray(P, dtype=float)
    n = P.shape[0]
    if lazy:
        P = 0.5 * (P + np.eye(n))
    pi = np.full(n, 1.0 / n) if initial is None else np.asarray(initial, dtype=float)
    if pi.shape != (n,) or not np.isclose(pi.sum(), 1.0):
        raise ValueError("Initial distribution must have one entry per state and sum to 1")
    for iteration in range(1, max_iter + 1):
        new_pi = pi @ P
        if np.abs(new_pi - pi).sum() < tol:
            return validate_distribution(new_pi), True, iteration
        pi = new_pi
    return validate_distribution(pi), False, max_iter


def validate_distribution(pi, tol=1e-8):
    pi = np.asarray(pi, dtype=float)
    if (pi < -tol).any() or not np.isclose(pi.sum(), 1.0, atol=tol):
        raise ValueError(f"Not a valid probability distribution: {pi}")
    return pi
