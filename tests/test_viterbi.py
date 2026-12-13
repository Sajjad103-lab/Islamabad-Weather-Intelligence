import itertools
import numpy as np
from src.hmm.viterbi import viterbi

PI = np.array([0.6, 0.4])
A = np.array([[0.7, 0.3], [0.4, 0.6]])
B = np.array([[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]])


def brute_best(obs):
    best, best_p = None, -1
    for path in itertools.product(range(2), repeat=len(obs)):
        p = PI[path[0]] * B[path[0], obs[0]]
        for t in range(1, len(obs)):
            p *= A[path[t - 1], path[t]] * B[path[t], obs[t]]
        if p > best_p:
            best, best_p = path, p
    return list(best), best_p


def test_hand_calculated_two_step_example():
    # delta1=[0.3,0.04]; delta2(0)=0.21*0.4=0.084; delta2(1)=0.09*0.3=0.027 -> path [0,0]
    path, logp = viterbi(PI, A, B, [0, 1])
    assert list(path) == [0, 0] and np.isclose(np.exp(logp), 0.084)


def test_matches_brute_force_and_backtracking():
    for obs in ([0, 1, 2], [2, 2, 2, 2], [0, 2, 0, 2, 1]):
        path, logp = viterbi(PI, A, B, obs)
        ref_path, ref_p = brute_best(obs)
        assert list(path) == ref_path and np.isclose(np.exp(logp), ref_p)


def test_variable_lengths_and_underflow():
    assert len(viterbi(PI, A, B, [1])[0]) == 1
    obs = np.random.default_rng(2).integers(0, 3, 5000)
    path, logp = viterbi(PI, A, B, obs)
    assert len(path) == 5000 and np.isfinite(logp)


def test_zero_probabilities_handled():
    B0 = np.array([[1.0, 0, 0], [0, 0.5, 0.5]])
    path, logp = viterbi(PI, A, B0, [0, 0, 1])
    assert np.isfinite(logp) and path[0] == 0 and path[2] == 1
