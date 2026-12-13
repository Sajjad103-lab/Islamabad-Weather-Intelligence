"""Plain-language findings written ONLY from measured results (no canned conclusions)."""
from math import comb

import numpy as np

from src.config import STATES


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value for discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def _paired(res, model_a, model_b):
    y = np.array(res["next_day_actual"])
    a = np.array(res["next_day_predictions"][model_a]); b = np.array(res["next_day_predictions"][model_b])
    only_a = int(((a == y) & (b != y)).sum()); only_b = int(((b == y) & (a != y)).sum())
    return only_a, only_b, mcnemar_exact(only_a, only_b)


def _verdict(p):
    return ("not statistically significant at the 5% level" if p >= 0.05
            else "statistically significant at the 5% level")


def findings(res, comp, meta=None):
    """Return {'discussion': [...], 'conclusion': [...]} as plain ASCII sentences."""
    m = res["metrics"]
    base, mk, hn = m["Same-as-today baseline"], m["Markov Chain"], m["HMM (next-day)"]
    maj, vit, fil = m["Majority-class reference"], m["HMM state inference (Viterbi)"], m["HMM state inference (filtering)"]
    n = base["n"]
    discussion = []

    b, c, p = _paired(res, "Markov Chain", "Same-as-today baseline")
    diff = (mk["accuracy"] - base["accuracy"]) * 100
    discussion.append(
        f"On the same {n} next-day test cases, the Markov chain reached {mk['accuracy']:.1%} accuracy and the same-as-today baseline "
        f"{base['accuracy']:.1%} ({diff:+.1f} percentage points); macro F1 was {mk['f1_macro']:.3f} versus {base['f1_macro']:.3f}. "
        f"Among the days where exactly one of the two was correct, the Markov chain was right on {b} and the baseline on {c}; an exact "
        f"McNemar test gives p = {p:.3f}, so the difference is {_verdict(p)}.")

    pred_counts = {s: int(sum(1 for x in res["next_day_predictions"]["Markov Chain"] if x == s)) for s in STATES}
    never = [s for s, k in pred_counts.items() if k == 0]
    discussion.append(
        "The Markov chain predicts the single most likely next state, so it predicts " +
        ", ".join(f"{s} on {k} days" for s, k in pred_counts.items()) + "." +
        (f" It never predicted {', '.join(never)}, so recall for {'those classes is' if len(never) > 1 else 'that class is'} 0; "
         "this follows from argmax prediction when no row of the transition matrix favours that state." if never else ""))

    hb, bb, hp = _paired(res, "HMM (next-day)", "Same-as-today baseline")
    discussion.append(
        f"The HMM next-day forecast (posterior of today's hidden state times A) scored {hn['accuracy']:.1%} accuracy and macro F1 {hn['f1_macro']:.3f} "
        f"on the same days; against the baseline it was right alone on {hb} days and wrong alone on {bb} days (McNemar p = {hp:.3f}, "
        f"{_verdict(hp)}). The majority-class reference, which always predicts {res['majority_state']}, scored {maj['accuracy']:.1%}.")

    cm = vit["confusion_matrix"]
    same_day_majority = cm[STATES.index(res["majority_state"])].sum() / cm.sum()
    discussion.append(
        f"For same-day state inference from humidity and pressure, Viterbi decoding reached {vit['accuracy']:.1%} accuracy "
        f"(macro F1 {vit['f1_macro']:.3f}) and forward filtering {fil['accuracy']:.1%}, against {same_day_majority:.1%} for always labelling a day "
        f"{res['majority_state']}. This task labels the same day with that day's observations, so it is easier than forecasting tomorrow and "
        "its accuracy must not be compared directly with the next-day figures.")

    for model in ("Markov Chain", "HMM state inference (Viterbi)"):
        pc = m[model]["per_class"]
        present = pc[pc["support"] > 0]
        worst = present["recall"].idxmin()
        discussion.append(f"For {model}, the class with the lowest recall was {worst} ({present.loc[worst, 'recall']:.2f}, support {int(present.loc[worst, 'support'])}).")

    mon, win = comp["Monsoon"], comp["Winter"]
    r = STATES.index("Rainy")
    discussion.append(
        f"Seasonally, the chance that a Rainy day is followed by another Rainy day was {mon['P'][r, r]:.1%} in the Monsoon matrix "
        f"({mon['n_transitions']} transitions) and {win['P'][r, r]:.1%} in the Winter matrix ({win['n_transitions']} transitions); "
        f"Rainy days made up {mon['distribution'][r]:.1%} of Monsoon days and {win['distribution'][r]:.1%} of Winter days. "
        "Entries estimated from few transitions are uncertain.")

    best = max(("Same-as-today baseline", "Markov Chain", "HMM (next-day)"), key=lambda k: m[k]["accuracy"])
    conclusion = [
        f"Using {len(res['train_df']) + len(res['test_df'])} days of Islamabad weather, a chronological split and identical test days for all next-day models, "
        f"the highest next-day accuracy was obtained by {best} ({m[best]['accuracy']:.1%}); the Markov chain scored {mk['accuracy']:.1%} versus "
        f"{base['accuracy']:.1%} for the same-as-today baseline, a difference that is {_verdict(p)}.",
        f"The HMM recovered the hidden weather state of the same day from humidity and pressure with {vit['accuracy']:.1%} accuracy (Viterbi).",
        "These are probabilistic estimates from a simple first-order model and are not official forecasts.",
    ]
    return {"discussion": discussion, "conclusion": conclusion}
