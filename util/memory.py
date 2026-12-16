from collections import Counter

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .masking import find_offsets, response_views


RESPONSES = ('F', 'S')
VARIANTS = {'finding': ('F',), 'shortcut': ('S',), 'joint': ('F', 'S'), 'symmetric': ('F', 'S')}


def response_rows(rows, kind, args):
    if kind == 'F':
        keep = (rows['group'] == 1) & (rows['finding_mask'] != '')
    else:
        keep = (rows['group'] == 2) & ((rows['shortcut_mask'] != '') | (rows['marker'] != '')) & (rows['overlap'] <= args.max_overlap)
    return rows[keep]


class Evidence:
    def __init__(self, rows, kind, args):
        self.kind, self.args = kind, args
        records = response_rows(rows, kind, args).to_dict('records')
        self.offsets = {r['case_id']: find_offsets(r, kind, args) for r in records}
        self.cases = [r for r in records if self.offsets[r['case_id']] is not None]
        self.n_skipped = len(records) - len(self.cases)

    def counts(self):
        return Counter(c['stratum'] for c in self.cases)

    def drops(self, model, case, operator='fill', sham=True, grad=False):
        views = response_views(case, self.kind, self.args, self.offsets[case['case_id']], operator, sham)
        k, mb = self.args.k_controls, self.args.micro_batch
        if grad:
            m = torch.cat([model.margin(views[i:i + mb]) for i in range(0, len(views), mb)])
        else:
            m = torch.from_numpy(model.margins(views, mb))
        control = m[1:k + 1].mean()
        return control - m[0], (control - m[k + 1]) if sham else None

    def measure(self, model, operator='fill', sham=True):
        rows = []
        for case in self.cases:
            drop, sham_drop = self.drops(model, case, operator, sham)
            rows.append({'case_id': case['case_id'], 'unit': case['unit'], 'stratum': case['stratum'], 'response': self.kind,
                         'operator': operator, 'drop': float(drop), 'sham': float(sham_drop) if sham else np.nan})
        return pd.DataFrame(rows, columns=['case_id', 'unit', 'stratum', 'response', 'operator', 'drop', 'sham'])

    def responses(self, model):
        frame = self.measure(model, sham=False)
        return {f'{b}|{self.kind}': float(part['drop'].mean()) for b, part in frame.groupby('stratum')}

    def gradients(self, model, sham=True):
        names, params = list(model.params), list(model.params.values())
        counts, out = self.counts(), {}
        tags = ('target', 'sham') if sham else ('target',)
        for case in tqdm(self.cases, desc=f'gradients {self.kind}'):
            values = self.drops(model, case, sham=sham, grad=True)
            for i, tag in enumerate(tags):
                grads = torch.autograd.grad(values[i] / counts[case['stratum']], params, retain_graph=i + 1 < len(tags))
                acc = out.setdefault((tag, case['stratum']), {n: torch.zeros_like(p, dtype=torch.float32) for n, p in zip(names, params)})
                for n, g in zip(names, grads):
                    acc[n] += g.float()
        return out


def measure_responses(model, evidences):
    out = {}
    for evidence in evidences:
        out.update(evidence.responses(model))
    return out


def compress(block, rank):
    if not rank:
        return {'G': block.float()}
    U, S, Vh = torch.linalg.svd(block.float(), full_matrices=False)
    return {'U': U[:, :rank].contiguous(), 'S': S[:rank].contiguous(), 'Vh': Vh[:rank].contiguous()}


def inner(stored, weight):
    if 'G' in stored:
        return (stored['G'] * weight).sum()
    return (stored['S'] * ((stored['U'].T @ weight) * stored['Vh']).sum(1)).sum()


def n_numbers(gradients, rank):
    return sum(v.numel() for g in gradients.values() for v in compress(g, rank).values())


def build_memory(gradients, rank, state0, scales, device):
    memory = []
    for key, grads in gradients.items():
        blocks = {n: {k: v.to(device) for k, v in compress(g, rank).items()} for n, g in grads.items()}
        anchor = sum(inner(blocks[n], state0[n].to(device).float()) for n in blocks).detach()
        memory.append({'key': key, 'response': key.split('|')[-1], 'blocks': blocks, 'anchor': anchor, 'scale': float(scales.get(key, 1.0))})
    return memory


def random_gradients(gradients, seed):
    generator = torch.Generator().manual_seed(seed)
    out = {}
    for key, grads in gradients.items():
        out[key] = {}
        for n, g in grads.items():
            r = torch.randn(g.shape, generator=generator)
            out[key][n] = r * g.norm() / r.norm()
    return out


def predicted_change(entry, params):
    return sum(inner(entry['blocks'][n], params[n].float()) for n in entry['blocks']) - entry['anchor']


def penalty(memory, params, variant, epsilon):
    total, deltas, active = 0.0, {}, {}
    for r in VARIANTS[variant]:
        entries = [e for e in memory if e['response'] == r]
        for e in entries:
            delta, s = predicted_change(e, params), e['scale']
            if variant == 'symmetric':
                excess = delta.abs() - epsilon * s
            else:
                excess = -delta - epsilon * s if r == 'F' else delta - epsilon * s
            value = torch.relu(excess / s) ** 2
            total = total + value / len(entries)
            deltas[e['key']], active[e['key']] = float(delta.detach()), bool(value.detach() > 0)
    return total, deltas, active
