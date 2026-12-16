import numpy as np
from sklearn.metrics import roc_auc_score


GROUPS = (1, 2, 3, 4)
TRANSITIONS = ((1, 1), (1, 0), (0, 1), (0, 0))


def wmean(x, w):
    x, w = np.asarray(x, dtype=float), np.asarray(w, dtype=float)
    total = w.sum()
    return float((w * x).sum() / total) if total > 0 else float('nan')


def balanced_accuracy(y, h, w=None):
    w = np.ones(len(y)) if w is None else w
    return 0.5 * (wmean(h[y == 1] == 1, w[y == 1]) + wmean(h[y == 0] == 0, w[y == 0]))


def select_threshold(margins, labels):
    margins, labels = np.asarray(margins, dtype=float), np.asarray(labels).astype(int)
    if labels.min() == labels.max():
        return 0.0
    values = np.unique(margins)
    candidates = np.concatenate([[values[0] - 1.0], (values[1:] + values[:-1]) / 2.0, [values[-1] + 1.0]])
    scores = [balanced_accuracy(labels, (margins > t).astype(int)) for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def endpoints(y, d, h0, h1, w):
    corrective = (y == 0) & (d == 1) & (h0 == 1)
    retained = (y == 1) & (d == 0) & (h0 == 1)
    return {'correction': wmean(h1[corrective] == 0, w[corrective]), 'regression': wmean(h1[retained] == 0, w[retained])}


def transitions(group, h0, h1, w):
    out = {}
    for g in GROUPS:
        sel = group == g
        for a, b in TRANSITIONS:
            out[f'G{g}|{a}to{b}'] = wmean((h0[sel] == a) & (h1[sel] == b), w[sel])
    return out


def classification(y, m, h, w):
    sens, spec = wmean(h[y == 1] == 1, w[y == 1]), wmean(h[y == 0] == 0, w[y == 0])
    both = w[y == 1].sum() > 0 and w[y == 0].sum() > 0
    return {'sensitivity': sens, 'specificity': spec, 'balanced_accuracy': 0.5 * (sens + spec),
            'auroc': float(roc_auc_score(y, m, sample_weight=w)) if both else float('nan')}


def matched_difference(outcome, exposed, strata, w):
    num = den = 0.0
    for s in np.unique(strata):
        a, b = (strata == s) & exposed, (strata == s) & ~exposed
        n1, n0 = w[a].sum(), w[b].sum()
        if n1 > 0 and n0 > 0:
            weight = n1 * n0 / (n1 + n0)
            num += weight * (wmean(outcome[a], w[a]) - wmean(outcome[b], w[b]))
            den += weight
    return num / den if den > 0 else float('nan')
