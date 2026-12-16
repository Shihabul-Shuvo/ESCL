import numpy as np
import pandas as pd


def summarize(point, replicates, ci):
    alpha = (100.0 - ci) / 2.0
    if isinstance(point, dict):
        return {k: summarize(point[k], [r.get(k, float('nan')) for r in replicates], ci) for k in point}
    reps = np.asarray(replicates, dtype=float)
    reps = reps[np.isfinite(reps)]
    if reps.size == 0 or point is None or not np.isfinite(point):
        return {'point': float(point) if point is not None else float('nan'), 'lo': float('nan'), 'hi': float('nan')}
    return {'point': float(point), 'lo': float(np.percentile(reps, alpha)), 'hi': float(np.percentile(reps, 100.0 - alpha))}


class ClusterBootstrap:
    def __init__(self, units, n_boot, seed, ci=95.0):
        self.uniques = pd.Index(sorted(set(map(str, units))))
        self.ci = float(ci)
        n = len(self.uniques)
        self.multiplicity = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=int(n_boot)).astype(float)

    def codes(self, units):
        return self.uniques.get_indexer(pd.Series(units).astype(str))

    def run(self, fn):
        point = fn(np.ones(len(self.uniques)))
        return summarize(point, [fn(m) for m in self.multiplicity], self.ci)
