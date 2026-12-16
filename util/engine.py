import numpy as np
import pandas as pd
import torch

from .utils import log, ensure_dir, save_json, load_json, append_jsonl, read_jsonl, resolve_device, resolve_dtype, set_seed
from .datasets import EXPERIMENTS, load_experiment, build_roles
from .masking import case_image
from .memory import RESPONSES, Evidence, build_memory, random_gradients, predicted_change, measure_responses, n_numbers
from .metrics import select_threshold
from .train import METHODS, train, run_summary, distance


STREAMS = ('corrective', 'comparison')
FROZEN = 'all|frozen|0'
MODEL = {}


class Workspace:
    def __init__(self, root):
        self.root = ensure_dir(root)
        self.cases = self.root / 'cases.csv'
        self.old = self.root / 'old_adapter.pt'
        self.threshold = self.root / 'threshold.json'
        self.premise = self.root / 'premise'
        self.memory = self.root / 'memory.pt'
        self.validate = self.root / 'validate'
        self.update = self.root / 'update'
        self.metrics = self.root / 'metrics'
        self.report = self.root / 'report'

    def adapter(self, run):
        return self.update / 'adapters' / f'{run.replace("|", "_")}.pt'


def get_model(args):
    if 'vlm' not in MODEL:
        from models import YesNoVLM
        set_seed(args.seed)
        MODEL['vlm'] = YesNoVLM(args.model, EXPERIMENTS[args.experiment]['question'], resolve_device(args.device), resolve_dtype(args.dtype),
                                args.lora_rank, args.lora_alpha, args.lora_targets, args.processor_kwargs, args.grad_checkpointing)
        MODEL['init'] = MODEL['vlm'].get_state()
    return MODEL['vlm']


def read_cases(ws):
    text = ['case_id', 'unit', 'stratum', 'path', 'finding_mask', 'shortcut_mask', 'marker']
    cases = pd.read_csv(ws.cases, dtype={c: str for c in text})
    cases[text] = cases[text].fillna('')
    return cases


def role(cases, name):
    return cases[cases['role'] == name].reset_index(drop=True)


def load_state(path):
    return torch.load(path, map_location='cpu')


def save_state(state, path):
    ensure_dir(path.parent)
    torch.save({n: v.detach().cpu() for n, v in state.items()}, path)


def device_of(model):
    return next(iter(model.params.values())).device


def score(model, rows, args):
    records = rows.to_dict('records')
    out = [model.margins([case_image(r, args) for r in records[i:i + args.micro_batch]], args.micro_batch)
           for i in range(0, len(records), args.micro_batch)]
    return np.concatenate(out) if out else np.zeros(0)


def uses_regions(args):
    return EXPERIMENTS[args.experiment]['regions']


def active_methods(args):
    return [m for m in args.methods if uses_regions(args) or not (METHODS[m].get('memory') or METHODS[m].get('regions'))]


def main_rank(args, ws):
    if args.memory_rank:
        return args.memory_rank
    path = ws.validate / 'operating_range.json'
    return load_json(path)['rank'] if path.exists() else max(args.ranks)


def stage_split(args, ws):
    if ws.cases.exists() and not args.overwrite:
        log('split: cases present')
        return
    cases = build_roles(load_experiment(args), args)
    cases.to_csv(ws.cases, index=False)
    table = cases.groupby(['role', 'group']).size().unstack(fill_value=0)
    log(f'split: images per role and group (group 0: shortcut status unknown)\n{table}')


def stage_old(args, ws):
    if ws.old.exists() and ws.threshold.exists() and not args.overwrite:
        log('old: checkpoint present')
        return
    cases = read_cases(ws)
    model = get_model(args)
    state, _, history = train(model, role(cases, 'old'), 'ordinary', args, MODEL['init'], args.old_steps, seed=args.seed)
    save_state(state, ws.old)
    dev = role(cases, 'dev')
    threshold = select_threshold(score(model, dev, args), dev['target'])
    save_json({'threshold': threshold, 'n_dev': len(dev), 'seconds_per_step': run_summary(history, state, state)['seconds_per_step']},
              ws.threshold)
    log(f'old: decision threshold {threshold:.3f} set on {len(dev)} old development images')


def stage_memory(args, ws):
    if not uses_regions(args):
        log('memory: not used in this experiment')
        return
    if ws.memory.exists() and not args.overwrite:
        log('memory: present')
        return
    cases = read_cases(ws)
    model = get_model(args)
    model.set_state(load_state(ws.old))
    rows = role(cases, 'memory')
    gradients, counts = {'target': {}, 'sham': {}}, {}
    for kind in RESPONSES:
        evidence = Evidence(rows, kind, args)
        log(f'memory: {kind} from {len(evidence.cases)} cases, {evidence.n_skipped} without {args.k_controls + 1} matched regions')
        for (tag, stratum), grads in evidence.gradients(model).items():
            gradients[tag][f'{stratum}|{kind}'] = {n: g.cpu() for n, g in grads.items()}
        counts.update({f'{b}|{kind}': n for b, n in evidence.counts().items()})
    torch.save({'gradients': gradients, 'counts': counts}, ws.memory)


def offset_state(state, direction, scale):
    return {n: state[n] + scale * direction[n] for n in state}


def unit_direction(vectors):
    norm = float(sum((v ** 2).sum() for v in vectors.values())) ** 0.5
    return {n: v / max(norm, 1e-12) for n, v in vectors.items()}


def derivative_check(model, state0, rows, args):
    out = []
    generator = torch.Generator().manual_seed(args.seed)
    for kind in RESPONSES:
        for stratum in sorted(rows['stratum'].unique()):
            evidence = Evidence(rows[rows['stratum'] == stratum], kind, args)
            evidence.cases = evidence.cases[:args.fd_cases]
            if not evidence.cases:
                continue
            model.set_state(state0)
            grads = {n: g.cpu() for n, g in evidence.gradients(model, sham=False)[('target', stratum)].items()}
            directions = {'gradient': unit_direction(grads),
                          'random': unit_direction({n: torch.randn(v.shape, generator=generator) for n, v in state0.items()})}
            for name, v in directions.items():
                analytic = float(sum((grads[n] * v[n]).sum() for n in v))
                for h in args.fd_steps:
                    values = []
                    for sign in (1.0, -1.0):
                        model.set_state(offset_state(state0, v, sign * h))
                        values.append(np.mean([float(evidence.drops(model, c, sham=False)[0]) for c in evidence.cases]))
                    fd = (values[0] - values[1]) / (2 * h)
                    out.append({'key': f'{stratum}|{kind}', 'response': kind, 'direction': name, 'step': h, 'n_cases': len(evidence.cases),
                                'analytic': analytic, 'finite_difference': fd, 'sign_agree': bool(np.sign(fd) == np.sign(analytic))})
    model.set_state(state0)
    return pd.DataFrame(out)


def prediction_summary(paths, column, epsilon):
    out = {}
    for r, part in paths[paths['observed'].notna()].groupby('response'):
        bound = epsilon * part['scale']
        harmful = part['observed'] < -bound if r == 'F' else part['observed'] > bound
        flagged = part[column] < -bound if r == 'F' else part[column] > bound
        out[r] = {'sign_agreement': float((np.sign(part[column]) == np.sign(part['observed'])).mean()),
                  'harmful_changes': int(harmful.sum()), 'missed_harmful_changes': int((harmful & ~flagged).sum())}
    return out


def stage_validate(args, ws):
    if not uses_regions(args):
        log('validate: not used in this experiment')
        return
    out = ws.validate / 'operating_range.json'
    if out.exists() and not args.overwrite:
        log('validate: operating range present')
        return
    cases = read_cases(ws)
    model = get_model(args)
    state0 = load_state(ws.old)
    gradients = torch.load(ws.memory)['gradients']['target']
    scales = load_json(ws.premise / 'scales.json')
    ensure_dir(ws.validate)
    derivative_check(model, state0, role(cases, 'memory'), args).to_csv(ws.validate / 'derivative.csv', index=False)
    device = device_of(model)
    dense = build_memory(gradients, 0, state0, scales, device)
    ranked = {r: {e['key']: e for e in build_memory(gradients, r, state0, scales, device)} for r in args.ranks}
    evidence = [Evidence(role(cases, 'dev'), kind, args) for kind in RESPONSES]
    model.set_state(state0)
    base = measure_responses(model, evidence)
    lam = args.lambdas[len(args.lambdas) // 2]
    checkpoints = sorted({max(1, int(round(f * args.steps))) for f in args.checkpoints})
    paths = []
    for method in ('ordinary', 'symmetric', 'joint'):
        _, states, _ = train(model, role(cases, 'corrective'), method, args, state0, args.steps, lam=lam, memory=dense,
                             checkpoints=checkpoints, seed=args.seed)
        for step, state in states.items():
            model.set_state(state)
            observed = measure_responses(model, evidence)
            params = {n: v.to(device) for n, v in state.items()}
            for e in dense:
                row = {'run': method, 'step': step, 'key': e['key'], 'response': e['response'], 'scale': e['scale'],
                       'distance': distance(state, state0), 'observed': observed.get(e['key'], np.nan) - base.get(e['key'], np.nan),
                       'dense': float(predicted_change(e, params))}
                row.update({f'rank{r}': float(predicted_change(ranked[r][e['key']], params)) for r in args.ranks})
                paths.append(row)
    model.set_state(state0)
    paths = pd.DataFrame(paths)
    paths.to_csv(ws.validate / 'paths.csv', index=False)
    compression = {r: {resp: float((part[f'rank{r}'] - part['dense']).abs().mean() / max(part['dense'].abs().mean(), 1e-12))
                       for resp, part in paths.groupby('response')} for r in args.ranks}
    feasible = [r for r in args.ranks if all(v <= args.rank_tolerance for v in compression[r].values())]
    rank = min(feasible) if feasible else 0
    record = next(iter(gradients.values()))
    save_json({'rank': rank, 'steps': args.steps, 'epsilon': args.epsilon, 'lambda': lam, 'max_distance': float(paths['distance'].max()),
               'compression': compression, 'numbers_per_record': {str(r): n_numbers(record, r) for r in [0] + list(args.ranks)},
               'prediction': prediction_summary(paths, 'dense' if rank == 0 else f'rank{rank}', args.epsilon)}, out)
    log(f'validate: selected memory rank {rank or "dense"}, tested distance up to {paths["distance"].max():.4f}')


def record_run(model, dev, args, ws, run, info):
    append_jsonl({'run': run, 'case_id': dev['case_id'].tolist(), 'margin': score(model, dev, args).tolist()}, ws.update / 'dev_scores.jsonl')
    append_jsonl({'run': run, **info}, ws.update / 'runs.jsonl')
    log(f'update: {run} done')


def stage_update(args, ws):
    cases = read_cases(ws)
    model = get_model(args)
    state0 = load_state(ws.old)
    threshold = load_json(ws.threshold)['threshold']
    if args.overwrite:
        for name in ('runs.jsonl', 'dev_scores.jsonl'):
            (ws.update / name).unlink(missing_ok=True)
    done = {r['run'] for r in read_jsonl(ws.update / 'runs.jsonl')}
    dev = role(cases, 'dev')
    methods = active_methods(args)
    if FROZEN not in done:
        model.set_state(state0)
        record_run(model, dev, args, ws, FROZEN, {'stream': 'all', 'method': 'frozen', 'lambda': 0.0, **run_summary([], state0, state0)})
    memories = {}
    needed = {METHODS[m].get('memory') for m in methods} - {None}
    if needed:
        saved = torch.load(ws.memory)['gradients']
        scales = load_json(ws.premise / 'scales.json')
        rank = main_rank(args, ws)
        sources = {'target': (saved['target'], rank), 'dense': (saved['target'], 0), 'sham': (saved['sham'], rank),
                   'random': (random_gradients(saved['target'], args.seed), rank)}
        memories = {k: build_memory(g, r, state0, scales, device_of(model)) for k, (g, r) in sources.items() if k in needed}
    for stream in STREAMS:
        rows = role(cases, stream)
        teacher = evidence = old_drops = None
        for method in methods:
            if method in ('frozen', 'threshold'):
                continue
            for lam in (args.lambdas if METHODS[method].get('lam') else [0.0]):
                run = f'{stream}|{method}|{lam:g}'
                if run in done:
                    continue
                if method in ('output', 'pct') and teacher is None:
                    model.set_state(state0)
                    teacher = dict(zip(rows['case_id'], score(model, rows, args)))
                if METHODS[method].get('regions') and evidence is None:
                    model.set_state(state0)
                    evidence = {kind: Evidence(rows, kind, args) for kind in RESPONSES}
                    old_drops = {(kind, c['case_id']): float(ev.drops(model, c, sham=False)[0]) for kind, ev in evidence.items() for c in ev.cases}
                state, _, history = train(model, rows, method, args, state0, args.steps, lam=lam, memory=memories.get(METHODS[method].get('memory')),
                                          teacher=teacher, threshold=threshold, evidence=evidence, old_drops=old_drops, seed=args.seed)
                save_state(state, ws.adapter(run))
                record_run(model, dev, args, ws, run, {'stream': stream, 'method': method, 'lambda': lam, **run_summary(history, state, state0)})
