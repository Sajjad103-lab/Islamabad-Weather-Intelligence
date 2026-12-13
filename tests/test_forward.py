import itertools
import numpy as np
from src.hmm.forward import forward, multi_sequence_log_likelihood

PI = np.array([0.6, 0.4])
A = np.array([[0.7, 0.3], [0.4, 0.6]])
B = np.array([[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]])


def brute_force_likelihood(obs):
    total = 0.0
    for path in itertools.product(range(2), repeat=len(obs)):
        p = PI[path[0]] * B[path[0], obs[0]]
        for t in range(1, len(obs)):
            p *= A[path[t - 1], path[t]] * B[path[t], obs[t]]
        total += p
    return total


def test_hand_calculated_two_step_example():
    # alpha1 = [0.3, 0.04]; alpha2 = [0.0904, 0.0342]; P(O) = 0.1246
    _, ll = forward(PI, A, B, [0, 1])
    assert np.isclose(np.exp(ll), 0.1246)


def test_matches_brute_force():
    for obs in ([0, 1, 2], [2, 2, 0, 1], [1]):
        assert np.isclose(np.exp(forward(PI, A, B, obs)[1]), brute_force_likelihood(obs))


def test_filtered_posterior_rows_sum_to_one():
    alpha, _ = forward(PI, A, B, [0, 1, 2])
    assert np.allclose(alpha.sum(axis=1), 1)
    assert np.allclose(alpha[0], [0.3 / 0.34, 0.04 / 0.34])


def test_no_underflow_on_long_sequence():
    rng = np.random.default_rng(1)
    obs = rng.integers(0, 3, 5000)
    ll = forward(PI, A, B, obs)[1]
    assert np.isfinite(ll) and ll < -1000          # true probability < 1e-300 would underflow


def test_missing_observation_is_uninformative():
    # Missing symbol (-1) => likelihood equals sum over the transition only
    _, ll = forward(PI, A, B, [0, -1])
    assert np.isclose(np.exp(ll), 0.34)            # P(o1)=0.3+0.04; second step marginalises to 1


def test_multiple_sequences():
    total = multi_sequence_log_likelihood(PI, A, B, [[0, 1], [0, 1]])
    assert np.isclose(total, 2 * np.log(0.1246))
