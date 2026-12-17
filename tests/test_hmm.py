import numpy as np
import pytest
from src.hmm.hmm_model import HiddenMarkovModel
from src.hmm.observations import MISSING, ObservationDiscretizer, observation_names


def test_discretizer_manual_thresholds():
    d = ObservationDiscretizer([40, 70], [945, 955])
    # humidity 30->0, 55->1, 80->2 ; pressure 940->0, 950->1, 960->2 ; symbol = h*3 + p
    assert list(d.transform([30, 55, 80, 40], [940, 950, 960, 955])) == [0, 4, 8, 5]
    assert d.transform_one(np.nan, 950) == MISSING
    assert d.transform_one(50, np.nan) == MISSING
    assert len(observation_names()) == 9 and d.symbol_name(MISSING) == "Missing"


def test_discretizer_fit_uses_given_data_only():
    d = ObservationDiscretizer().fit(np.arange(0, 91), np.arange(900, 991))
    assert d.humidity_thresholds == pytest.approx([30, 60]) and d.pressure_thresholds == pytest.approx([930, 960])
    with pytest.raises(ValueError):
        ObservationDiscretizer().fit([1], [2])
    with pytest.raises(RuntimeError):
        ObservationDiscretizer().transform([1], [2])


def test_parameter_estimation_by_hand_and_normalisation():
    # states 0,0,1,2,2,0 with symbols 0,1,2,3,3,0; estimate frequencies directly
    hmm = HiddenMarkovModel(n_symbols=9).fit([([0, 0, 1, 2, 2, 0], [0, 1, 2, 3, 3, 0])])
    assert np.allclose(hmm.pi, [1, 0, 0])
    assert np.allclose(hmm.A, [[0.5, 0.5, 0], [0, 0, 1], [0.5, 0, 0.5]])
    assert np.isclose(hmm.B[0, 0], 2 / 3) and np.isclose(hmm.B[0, 1], 1 / 3)
    assert np.isclose(hmm.B[1, 2], 1.0) and np.isclose(hmm.B[2, 3], 1.0)
    assert hmm.validate()


def test_unobserved_rows_use_explicit_probability_fallbacks():
    hmm = HiddenMarkovModel().fit([([0, 0, 1], [0, 1, 2])])
    assert np.allclose(hmm.A[2], [0, 0, 1])
    assert np.allclose(hmm.B[2], np.full(9, 1 / 9))
    assert hmm.validate()


def test_parameter_matrices_are_normalised_without_pseudocounts():
    hmm = HiddenMarkovModel().fit([([0, 1, 2, 1], [0, 4, 8, 4])])
    assert np.allclose(hmm.A.sum(axis=1), 1) and np.allclose(hmm.B.sum(axis=1), 1)
    assert np.isclose(hmm.pi.sum(), 1)
    assert (hmm.B >= 0).all() and (hmm.B <= 1).all()
    assert (hmm.A_counts == 0).any()


def test_unlabelled_days_ignored_in_training():
    hmm = HiddenMarkovModel(n_symbols=9).fit([([0, -1, 1], [0, 0, 1])])
    assert hmm.A_counts.sum() == 0                      # missing label breaks both transitions
    assert hmm.B_counts.sum() == 2


def test_predict_next_is_posterior_times_A_and_differs_from_likelihood():
    hmm = HiddenMarkovModel().fit([([0, 0, 1, 2, 1, 0], [0, 1, 4, 8, 4, 0])])
    post, nxt = hmm.predict_next([0, 1, 4])
    assert np.isclose(post.sum(), 1) and np.isclose(nxt.sum(), 1)
    assert np.allclose(nxt, post @ hmm.A)
    assert hmm.log_likelihood([0, 1, 4]) < 0            # a likelihood, not a forecast distribution


def test_length_mismatch_rejected():
    with pytest.raises(ValueError):
        HiddenMarkovModel().fit([([0, 1], [0])])
