import numpy as np
import pytest
from src.markov.prediction import initial_distribution, predict_n_days, predict_next_day
from src.markov.transition_matrix import (MarkovChain, count_transitions,
                                          counts_to_probabilities, validate_stochastic_matrix)

S, C, R = "Sunny", "Cloudy", "Rainy"
STATES = [S, C, R]


def test_transition_counts_manual_example():
    # Sunny->Cloudy->Rainy->Cloudy->Sunny : S->C, C->R, R->C, C->S
    counts = count_transitions([S, C, R, C, S])
    expected = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    assert (counts == expected).all()


def test_gaps_are_not_counted():
    counts = count_transitions([S, None, C, C])
    assert counts.sum() == 1 and counts[1, 1] == 1


def test_unknown_state_rejected():
    with pytest.raises(ValueError):
        count_transitions([S, "Foggy"])


def test_probabilities_normalised_and_manual_values():
    P, empty = counts_to_probabilities(count_transitions([S, C, R, C, S]))
    assert empty == []
    assert np.allclose(P, [[0, 1, 0], [0.5, 0, 0.5], [0, 1, 0]])
    validate_stochastic_matrix(P)


def test_empty_row_policies_and_smoothing():
    counts = count_transitions([S, S, S])          # Cloudy, Rainy have no outgoing transitions
    P, empty = counts_to_probabilities(counts)
    assert empty == [1, 2] and np.allclose(P[1], 1 / 3)
    P2, _ = counts_to_probabilities(counts, empty_row="self")
    assert P2[2, 2] == 1.0
    with pytest.raises(ValueError):
        counts_to_probabilities(counts, empty_row="raise")
    P3, empty3 = counts_to_probabilities(counts, smoothing=1.0)
    assert empty3 == [] and np.allclose(P3.sum(axis=1), 1)
    assert np.isclose(P3[0, 0], 3 / 5)             # (2+1)/(2+3)


def test_next_day_and_n_day_prediction():
    P = np.array([[0.5, 0.3, 0.2], [0.2, 0.6, 0.2], [0.3, 0.3, 0.4]])
    s0 = initial_distribution(S, STATES)
    assert np.allclose(predict_next_day(P, s0), [0.5, 0.3, 0.2])    # S1 = S0 P
    out = predict_n_days(P, s0, 3)
    assert out.shape == (3, 3)
    assert np.allclose(out[1], [0.5 * 0.5 + 0.3 * 0.2 + 0.2 * 0.3, 0.5 * 0.3 + 0.3 * 0.6 + 0.2 * 0.3,
                                0.5 * 0.2 + 0.3 * 0.2 + 0.2 * 0.4])  # hand-computed S2
    assert np.allclose(out[2], s0 @ np.linalg.matrix_power(P, 3))    # S3 = S0 P^3
    assert np.allclose(out.sum(axis=1), 1)
    for bad in (0, -2, 1.5):
        with pytest.raises(ValueError):
            predict_n_days(P, s0, bad)


def test_markov_chain_class():
    chain = MarkovChain().fit([S, C, R, C, S])
    assert chain.counts.sum() == 4 and chain.empty_states == []
    assert chain.probability_dataframe().loc[C, S] == 0.5
    with pytest.raises(ValueError):
        chain.state_index("Foggy")
