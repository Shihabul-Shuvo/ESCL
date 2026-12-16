import numpy as np
import pandas as pd
import torch

from .utils import log, ensure_dir, save_json, load_json, read_jsonl
from .datasets import EXPERIMENTS
from .masking import OPERATORS
from .memory import RESPONSES, Evidence, build_memory, predicted_change, measure_responses
from .metrics import wmean, balanced_accuracy, select_threshold, endpoints, transitions, classification, matched_difference
from .bootstrap import ClusterBootstrap
from .engine import (STREAMS, FROZEN, get_model, read_cases, role, load_state, device_of, score, uses_regions, main_rank)


def finite(value, default):
    return value if value is not None and np.isfinite(value) else default


def premise_statistics(drops, dev, args):
    boot = ClusterBootstrap(pd.concat([drops['unit'], dev['unit']]), args.n_boot, args.seed, args.ci)
    results = {'responses': {}}
    for (r, operator), part in drops.groupby(['response', 'operator']):
        codes, target, sham = boot.codes(part['unit']), part['drop'].to_numpy(), part['sham'].to_numpy()
        stats = boot.run(lambda m: {'target': wmean(target, m[codes]), 'sham': wmean(sham, m[codes]), 'difference': wmean(target - sham, m[codes])})
        results['responses'][f'{r}|{operator}'] = {**stats, 'n_cases': int(len(part))}
    match = EXPERIMENTS[args.experiment]['match']
    columns = ['case_id', 'h0'] + ([match] if match not in drops.columns else [])
    s = drops[(drops['response'] == 'S') & (drops['operator'] == 'fill')].merge(dev[columns].drop_duplicates('case_id'), on='case_id')
    exposed, fp, strata, codes = s['drop'].to_numpy() > 0, s['h0'].to_numpy(), s[match].astype(str).to_numpy(), boot.codes(s['unit'])
    check = boot.run(lambda m: matched_difference(fp, exposed, strata, m[codes]))
    n1, n0 = int(exposed.sum()), int((~exposed).sum())
    if min(n1, n0) < args.premise_min:
        verdict = 'inconclusive'
    else:
        verdict = 'present' if finite(check['lo'], -np.inf) > 0 else 'not shown'
    finding = results['responses'].get('F|fill', {}).get('target', {})
    results['premise'] = {'fp_difference': check, 'n_sensitive': n1, 'n_insensitive': n0, 'matched_on': match, 'shortcut': verdict,
                          'finding_reliable': bool(finite(finding.get('lo'), -np.inf) > 0)}
    return results


def stage_premise(args, ws):
    if not uses_regions(args):
        log('premise: not used in this experiment')
        return
    out = ws.premise / 'premise.json'
    if out.exists() and not args.overwrite:
        log('premise: present')
        return
    cases = read_cases(ws)
    model = get_model(args)
    model.set_state(load_state(ws.old))
    threshold = load_json(ws.threshold)['threshold']
    dev = role(cases, 'dev')
    frames = []
    for kind in RESPONSES:
        evidence = Evidence(dev, kind, args)
        log(f'premise: {kind} on {len(evidence.cases)} development cases, {evidence.n_skipped} without matched regions')
        frames += [evidence.measure(model, operator) for operator in OPERATORS]
    drops = pd.concat(frames, ignore_index=True)
    ensure_dir(ws.premise)
    drops.to_csv(ws.premise / 'dev_drops.csv', index=False)
    scales = {}
    for (b, r), part in drops[drops['operator'] == 'fill'].groupby(['stratum', 'response']):
        s = float(part['drop'].std(ddof=1)) if len(part) > 1 else float('nan')
        scales[f'{b}|{r}'] = s if np.isfinite(s) and s > 0 else 1.0
    save_json(scales, ws.premise / 'scales.json')
    dev = dev.assign(h0=(score(model, dev, args) > threshold).astype(int))
    results = premise_statistics(drops, dev, args)
    save_json(results, out)
    log(f'premise: shortcut {results["premise"]["shortcut"]}, finding response reliable: {results["premise"]["finding_reliable"]}')


def dev_statistics(margins, m0, dev, threshold, cut):
    y, d = dev['y'].to_numpy(), dev['d'].to_numpy()
    h0, h1 = (m0 > threshold).astype(int), (margins > cut).astype(int)
    return {**endpoints(y, d, h0, h1, np.ones(len(dev))), 'balanced_accuracy': balanced_accuracy(y, h1)}


def select_operating_points(runs, scores, dev, threshold, args):
    m0 = scores[FROZEN][dev['case_id']].to_numpy()
    stats = {run: dev_statistics(scores[run][dev['case_id']].to_numpy(), m0, dev, threshold, threshold) for run in runs}

    def pick(candidates, ok):
        feasible = [c for c in candidates if ok(stats[c])]
        if feasible:
            return max(feasible, key=lambda c: (finite(stats[c]['correction'], -np.inf), -finite(stats[c]['regression'], np.inf)))
        return min(candidates, key=lambda c: finite(stats[c]['regression'], np.inf))

    rows = []
    for stream in STREAMS:
        by_method = {}
        for run, info in runs.items():
            if info['stream'] == stream:
                by_method.setdefault(info['method'], []).append(run)
        if not by_method:
            continue
        comparator = args.comparator if args.comparator in by_method else 'ordinary'
        comp = pick(by_method[comparator], lambda s: s['regression'] <= args.regression_limit)
        ok = lambda s: (s['regression'] <= args.regression_limit and s['regression'] - stats[comp]['regression'] <= args.regression_margin
                        and s['balanced_accuracy'] >= stats[comp]['balanced_accuracy'] - args.ba_margin)
        chosen = {method: comp if method == comparator else pick(candidates, ok) for method, candidates in by_method.items()}
        chosen['frozen'] = FROZEN
        for method, run in chosen.items():
            rows.append({'stream': stream, 'method': method, 'run': run, 'lambda': runs[run]['lambda'], 'threshold': threshold,
                         **{f'dev_{k}': v for k, v in stats[run].items()}})
        if 'threshold' in args.methods:
            cut = select_threshold(m0, dev['y'])
            rows.append({'stream': stream, 'method': 'threshold', 'run': FROZEN, 'lambda': 0.0, 'threshold': cut,
                         **{f'dev_{k}': v for k, v in dev_statistics(m0, m0, dev, threshold, cut).items()}})
    return pd.DataFrame(rows)


def test_statistics(frame, test, comparator, args):
    boot = ClusterBootstrap(test['unit'], args.n_boot, args.seed, args.ci)
    codes = boot.codes(test['unit'])
    y, d, group = test['y'].to_numpy(), test['d'].to_numpy(), test['group'].to_numpy()
    h0 = frame['h0'].iloc[:len(test)].to_numpy()
    arrays = {m: (part['h1'].to_numpy(), part['m1'].to_numpy()) for m, part in frame.groupby('method', sort=False)}
    comparator = comparator if comparator in arrays else 'ordinary'

    def fn(mult):
        w, out = mult[codes], {}
        for method, (h1, m1) in arrays.items():
            values = {**endpoints(y, d, h0, h1, w), **classification(y, m1, h1, w), **transitions(group, h0, h1, w)}
            out.update({f'{method}|{k}': v for k, v in values.items()})
        for method in arrays:
            for name, key in (('correction_gain', 'correction'), ('regression_difference', 'regression'), ('ba_difference', 'balanced_accuracy')):
                out[f'{method}|{name}'] = out[f'{method}|{key}'] - out[f'{comparator}|{key}']
        return out

    stats = boot.run(fn)
    results = {m: {k.split('|', 1)[1]: v for k, v in stats.items() if k.startswith(m + '|')} for m in arrays}
    for s in results.values():
        limits = (finite(s['regression']['hi'], np.inf) <= args.regression_limit
                  and finite(s['regression_difference']['hi'], np.inf) <= args.regression_margin
                  and finite(s['ba_difference']['lo'], -np.inf) >= -args.ba_margin)
        s['decision'] = {'limits_hold': bool(limits), 'superior': bool(limits and finite(s['correction_gain']['lo'], -np.inf) > 0)}
    return results, comparator


def locked_responses(model, ws, test, selection, state0, args):
    gradients = torch.load(ws.memory)['gradients']['target']
    memory = build_memory(gradients, main_rank(args, ws), state0, load_json(ws.premise / 'scales.json'), device_of(model))
    evidence = [Evidence(test, kind, args) for kind in RESPONSES]
    model.set_state(state0)
    base = measure_responses(model, evidence)
    rows = []
    for run in [r for r in selection['run'].unique() if r != FROZEN]:
        state = load_state(ws.adapter(run))
        model.set_state(state)
        observed = measure_responses(model, evidence)
        params = {n: v.to(device_of(model)) for n, v in state.items()}
        for e in memory:
            rows.append({'run': run, 'key': e['key'], 'response': e['response'], 'scale': e['scale'], 'predicted': float(predicted_change(e, params)),
                         'observed': observed.get(e['key'], np.nan) - base.get(e['key'], np.nan)})
    return pd.DataFrame(rows)


def training_rows(runs, selection, ws):
    path = ws.validate / 'operating_range.json'
    limit = load_json(path)['max_distance'] if path.exists() else np.nan
    rows = []
    for row in selection.to_dict('records'):
        info = runs[row['run']]
        reference = runs.get(f'{row["stream"]}|ordinary|0', {}).get('seconds_per_step', np.nan)
        rows.append({'stream': row['stream'], 'method': row['method'], 'lambda': row['lambda'], 'seconds_per_step': info['seconds_per_step'],
                     'overhead': info['seconds_per_step'] / reference if reference else np.nan, 'active_F': info['active_F'],
                     'active_S': info['active_S'], 'distance': info['distance'], 'out_of_range': bool(info['distance'] > limit)})
    return rows


def stage_evaluate(args, ws):
    cases = read_cases(ws)
    threshold = load_json(ws.threshold)['threshold']
    runs = {r['run']: r for r in read_jsonl(ws.update / 'runs.jsonl')}
    scores = {r['run']: pd.Series(r['margin'], index=r['case_id']) for r in read_jsonl(ws.update / 'dev_scores.jsonl')}
    dev, test = role(cases, 'dev'), role(cases, 'test')
    selection = select_operating_points(runs, scores, dev, threshold, args)
    ensure_dir(ws.metrics)
    selection.to_csv(ws.metrics / 'selection.csv', index=False)
    model = get_model(args)
    state0 = load_state(ws.old)
    margins = {}
    for run in selection['run'].unique():
        model.set_state(state0 if run == FROZEN else load_state(ws.adapter(run)))
        margins[run] = score(model, test, args)
    m0 = margins[FROZEN]
    frame = pd.concat([test[['case_id', 'unit', 'y', 'd', 'group']].assign(
        stream=row['stream'], method=row['method'], m0=m0, h0=(m0 > threshold).astype(int), m1=margins[row['run']],
        h1=(margins[row['run']] > row['threshold']).astype(int)) for row in selection.to_dict('records')], ignore_index=True)
    frame.to_csv(ws.metrics / 'test_cases.csv', index=False)
    results = {'threshold': threshold, 'n_test': len(test), 'n_test_units': int(test['unit'].nunique()), 'streams': {}, 'comparator': {}}
    for stream in STREAMS:
        part = frame[frame['stream'] == stream]
        if not part.empty:
            results['streams'][stream], results['comparator'][stream] = test_statistics(part, test, args.comparator, args)
    results['training'] = training_rows(runs, selection, ws)
    if uses_regions(args):
        locked_responses(model, ws, test, selection, state0, args).to_csv(ws.metrics / 'responses.csv', index=False)
    model.set_state(state0)
    save_json(results, ws.metrics / 'results.json')
    for stream, methods in results['streams'].items():
        joint = methods.get('joint', {}).get('decision')
        if joint:
            log(f'evaluate: {stream} stream, joint rule superior to {results["comparator"][stream]}: {joint["superior"]}')
