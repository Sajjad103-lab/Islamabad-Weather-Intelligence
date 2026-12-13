import numpy as np
from src.markov.steady_state import steady_state_distribution


def test_steady_state_satisfies_pi_P_equals_pi():
    P = np.array([[0.5, 0.3, 0.2], [0.2, 0.6, 0.2], [0.3, 0.3, 0.4]])
    pi, converged, iters = steady_state_distribution(P)
    assert converged and np.isclose(pi.sum(), 1)
    assert np.allclose(pi @ P, pi, atol=1e-8)
    w, v = np.linalg.eig(P.T)                      # independent check via eigenvector
    ref = np.real(v[:, np.argmax(np.real(w))]); ref /= ref.sum()
    assert np.allclose(pi, ref, atol=1e-7)


def test_two_state_hand_example():
    # pi = (b, a)/(a+b) for [[1-a, a],[b, 1-b]]; a=0.2, b=0.4 -> (2/3, 1/3)
    pi, ok, _ = steady_state_distribution(np.array([[0.8, 0.2], [0.4, 0.6]]))
    assert ok and np.allclose(pi, [2 / 3, 1 / 3], atol=1e-8)


def test_periodic_chain_does_not_converge_but_lazy_does():
    P = np.array([[0, 1, 0], [0.5, 0, 0.5], [0, 1, 0]])   # period 2
    _, converged, iters = steady_state_distribution(P, max_iter=500)
    assert not converged and iters == 500
    pi, ok, _ = steady_state_distribution(P, lazy=True)
    assert ok and np.allclose(pi, [0.25, 0.5, 0.25], atol=1e-7)


def test_invalid_initial_rejected():
    import pytest
    with pytest.raises(ValueError):
        steady_state_distribution(np.eye(2), initial=[0.3, 0.3])
