"""Hidden Markov Model for weather: hidden = Sunny/Cloudy/Rainy, observed = humidity+pressure.

Parameters are estimated by maximum-likelihood counting on TRAINING data:
  pi(i)   = P(S_1 = i)          (first day of each contiguous segment)
  A(i,j)  = P(S_t = j | S_{t-1} = i)
  B(j,k)  = P(O_t = k | S_t = j)
with no pseudocounts. Empty transition rows remain in their current state; states with no
observed emissions receive a uniform emission row. Weather labels are used only for training, never as
observation symbols. Training data is a list of "segments": (states, observations) integer
arrays of equal length for runs of consecutive days; states < 0 or obs < 0 mean missing.
"""
import numpy as np

from src.config import STATES
from src.hmm.forward import forward
from src.hmm.observations import N_SYMBOLS
from src.hmm.viterbi import viterbi
from src.markov.transition_matrix import validate_stochastic_matrix


class HiddenMarkovModel:
    def __init__(self, states=STATES, n_symbols=N_SYMBOLS):
        self.states = list(states)
        self.n_states = len(self.states)
        self.n_symbols = n_symbols
        self.pi = self.A = self.B = None
        self.pi_counts = self.A_counts = self.B_counts = None

    def fit(self, segments):
        N, M = self.n_states, self.n_symbols
        pi_c, A_c, B_c = np.zeros(N), np.zeros((N, N)), np.zeros((N, M))
        for states, obs in segments:
            states, obs = np.asarray(states, dtype=int), np.asarray(obs, dtype=int)
            if len(states) != len(obs):
                raise ValueError("states and observations must have equal length")
            if ((states >= N).any() or (states < -1).any()
                    or (obs >= M).any() or (obs < -1).any()):
                raise ValueError("State or observation symbol is outside the model's range")
            if len(states) and states[0] >= 0:
                pi_c[states[0]] += 1
            for t in range(len(states)):
                if states[t] >= 0 and obs[t] >= 0:
                    B_c[states[t], obs[t]] += 1
                if t > 0 and states[t - 1] >= 0 and states[t] >= 0:
                    A_c[states[t - 1], states[t]] += 1
        self.pi_counts, self.A_counts, self.B_counts = pi_c, A_c, B_c
        if pi_c.sum() == 0:
            raise ValueError("Training data has no initial weather state")
        self.pi = pi_c / pi_c.sum()
        self.A = self._normalise_rows(A_c, empty_row="self")
        self.B = self._normalise_rows(B_c, empty_row="uniform")
        self.validate()
        return self

    @staticmethod
    def _normalise_rows(M, empty_row):
        totals = M.sum(axis=1, keepdims=True)
        result = np.zeros_like(M, dtype=float)
        populated = totals[:, 0] > 0
        result[populated] = M[populated] / totals[populated]
        for index in np.flatnonzero(~populated):
            if empty_row == "self":
                result[index, index] = 1.0
            else:
                result[index] = 1.0 / M.shape[1]
        return result

    def validate(self):
        if not np.isclose(self.pi.sum(), 1.0):
            raise ValueError("pi must sum to 1")
        validate_stochastic_matrix(self.A)
        # B is (states x symbols), not square: check range and row sums directly.
        if (self.B < 0).any() or (self.B > 1).any() or not np.allclose(self.B.sum(axis=1), 1.0):
            raise ValueError("Each row of the emission matrix B must be a probability distribution")
        return True

    # ---- inference -------------------------------------------------------
    def log_likelihood(self, observations):
        return forward(self.pi, self.A, self.B, observations)[1]

    def filtered_posteriors(self, observations):
        return forward(self.pi, self.A, self.B, observations)[0]

    def decode(self, observations):
        """Viterbi: most probable hidden-state path and its log probability."""
        return viterbi(self.pi, self.A, self.B, observations)

    def predict_next(self, observations):
        """Return (posterior of latest day, next-day distribution = posterior @ A)."""
        posterior = self.filtered_posteriors(observations)[-1]
        return posterior, posterior @ self.A
