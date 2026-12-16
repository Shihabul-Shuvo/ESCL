import time

import numpy as np
import torch
import torch.nn.functional as F

from .masking import case_image
from .memory import penalty, RESPONSES


METHODS = {
    'frozen': {},
    'threshold': {},
    'ordinary': {},
    'balanced': {},
    'output': {'lam': True},
    'pct': {'lam': True},
    'l2': {'lam': True},
    'finding': {'lam': True, 'memory': 'target', 'variant': 'finding'},
    'shortcut': {'lam': True, 'memory': 'target', 'variant': 'shortcut'},
    'joint': {'lam': True, 'memory': 'target', 'variant': 'joint'},
    'symmetric': {'lam': True, 'memory': 'target', 'variant': 'symmetric'},
    'joint-dense': {'lam': True, 'memory': 'dense', 'variant': 'joint'},
    'random': {'lam': True, 'memory': 'random', 'variant': 'joint'},
    'sham': {'lam': True, 'memory': 'sham', 'variant': 'joint'},
    'rcl': {'lam': True, 'regions': True},
    'region': {'lam': True, 'regions': True},
}
PCT_ALPHA, PCT_BETA = 1.0, 5.0


def batch_order(rows, balanced, n, seed):
    rng = np.random.default_rng(seed)
    if balanced:
        key = rows['target'].astype(int).astype(str) + '|' + rows['d'].fillna(-1).astype(int).astype(str)
        weight = 1.0 / key.map(key.value_counts()).to_numpy(dtype=float)
        return rng.choice(len(rows), size=n, p=weight / weight.sum())
    return np.concatenate([rng.permutation(len(rows)) for _ in range(n // len(rows) + 1)])[:n]


def distance(state, state0):
    return float(sum(((state[n].float().cpu() - state0[n].float().cpu()) ** 2).sum() for n in state) ** 0.5)


def region_term(model, evidence, old_drops, method, lam, args, rng):
    pool = [(kind, case) for kind, ev in evidence.items() for case in ev.cases]
    if not pool:
        return
    picks = rng.choice(len(pool), size=min(args.region_batch, len(pool)), replace=False)
    for j in picks:
        kind, case = pool[j]
        drop, _ = evidence[kind].drops(model, case, sham=False, grad=True)
        if method == 'rcl':
            value = (drop - old_drops[(kind, case['case_id'])]) ** 2
        else:
            value = torch.relu(-drop if kind == 'F' else drop) ** 2
        (lam * value / len(picks)).backward()


def train(model, rows, method, args, state0, steps, lam=0.0, memory=None, teacher=None, threshold=0.0, evidence=None,
          old_drops=None, checkpoints=(), seed=0):
    model.set_state(state0)
    params = model.params
    optimizer = torch.optim.AdamW(list(params.values()), lr=args.lr, weight_decay=0.0)
    records = rows.to_dict('records')
    size, micro = args.batch_size, args.micro_batch
    order = batch_order(rows, method == 'balanced', steps * size, seed)
    rng = np.random.default_rng(seed + 1)
    variant = METHODS[method].get('variant')
    states, history = {}, []
    for step in range(steps):
        start = time.time()
        optimizer.zero_grad()
        batch = [records[i] for i in order[step * size:(step + 1) * size]]
        for i in range(0, size, micro):
            chunk = batch[i:i + micro]
            m = model.margin([case_image(c, args) for c in chunk])
            y = torch.tensor([float(c['target']) for c in chunk], device=m.device)
            loss = (F.softplus(m) - y * m).sum() / size
            if method in ('output', 'pct'):
                m0 = torch.tensor([teacher[c['case_id']] for c in chunk], device=m.device, dtype=m.dtype)
                kd = F.binary_cross_entropy_with_logits(m, torch.sigmoid(m0), reduction='none')
                weight = 1.0 if method == 'output' else PCT_ALPHA + PCT_BETA * ((m0 > threshold).float() == y).float()
                loss = loss + lam * (weight * kd).sum() / size
            loss.backward()
        entry = {}
        if method == 'l2':
            (lam * sum(((p - state0[n].to(p.device)) ** 2).sum() for n, p in params.items())).backward()
        if variant:
            value, deltas, active = penalty(memory, params, variant, args.epsilon)
            if torch.is_tensor(value):
                (lam * value).backward()
            entry.update(deltas=deltas, active=active)
        if METHODS[method].get('regions'):
            region_term(model, evidence, old_drops, method, lam, args, rng)
        optimizer.step()
        entry['seconds'] = time.time() - start
        history.append(entry)
        if step + 1 in checkpoints:
            states[step + 1] = model.get_state()
    return model.get_state(), states, history


def run_summary(history, state, state0):
    out = {'seconds_per_step': float(np.mean([h['seconds'] for h in history])) if history else 0.0, 'distance': distance(state, state0)}
    for r in RESPONSES:
        flags = [any(v for k, v in h['active'].items() if k.endswith('|' + r)) for h in history
                 if any(k.endswith('|' + r) for k in h.get('active', {}))]
        out[f'active_{r}'] = float(np.mean(flags)) if flags else float('nan')
    return out
