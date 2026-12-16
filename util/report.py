import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .utils import log, ensure_dir, load_json
from .metrics import GROUPS, TRANSITIONS
from .memory import RESPONSES
from .engine import STREAMS, read_cases, uses_regions


INK = '#3a3a3a'
BLUE = '#257de0'
GRAY = '#8a8a8a'
GRID = '#e3e3e3'
BAND = '#e8f1fb'
RESPONSE_NAMES = {'F': 'finding response $F$', 'S': 'shortcut response $S$'}
RUN_MARKERS = {'ordinary': 'o', 'symmetric': 's', 'joint': '^'}
LABELLED = ('joint', 'ordinary', 'frozen', 'threshold')
STYLE = {
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
    'font.size': 11, 'axes.labelsize': 11.5, 'xtick.labelsize': 10.5, 'ytick.labelsize': 10.5, 'legend.fontsize': 10.5,
    'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': INK, 'xtick.color': INK, 'ytick.color': INK,
    'axes.linewidth': 1.0, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
    'grid.linewidth': 0.8, 'axes.axisbelow': True, 'legend.frameon': False, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03,
    'pdf.fonttype': 42,
}


def fmt(s, digits=3):
    if not isinstance(s, dict) or s.get('point') is None:
        return 'n/a'
    if s.get('lo') is None or s.get('hi') is None:
        return f'{s["point"]:.{digits}f}'
    return f'{s["point"]:.{digits}f} [{s["lo"]:.{digits}f}, {s["hi"]:.{digits}f}]'


def point(s):
    return np.nan if not isinstance(s, dict) or s.get('point') is None else s['point']


def bounds(s):
    p = point(s)
    lo, hi = (s or {}).get('lo'), (s or {}).get('hi')
    return [[p - lo if lo is not None else 0.0], [hi - p if hi is not None else 0.0]]


def save(fig, out, name):
    fig.savefig(out / f'{name}.pdf')
    fig.savefig(out / f'{name}.png', dpi=300)
    plt.close(fig)


def figure_tradeoff(results, args, out):
    streams = [s for s in STREAMS if s in results['streams']]
    fig, axes = plt.subplots(1, len(streams), figsize=(4.2 * len(streams), 3.6), squeeze=False, sharey=True)
    for ax, stream in zip(axes[0], streams):
        comparator = results['comparator'][stream]
        ax.axvspan(-0.02, args.regression_limit, color=BAND, zorder=0, lw=0)
        ax.axvline(args.regression_limit, color=GRAY, ls='--', lw=1.0)
        labels = {}
        for method, s in results['streams'][stream].items():
            x, y = point(s['regression']), point(s['correction'])
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            highlight = method in ('joint', comparator)
            colour = BLUE if highlight else GRAY
            ax.errorbar(x, y, xerr=bounds(s['regression']), yerr=bounds(s['correction']), fmt='o', ms=8 if highlight else 6,
                        mfc=colour if method == 'joint' or not highlight else 'white', mec=colour, mew=1.6, ecolor=colour, elinewidth=1.2,
                        capsize=0, zorder=3 if highlight else 2)
            if highlight or method in LABELLED:
                labels.setdefault((round(x, 3), round(y, 3)), []).append(method)
        for (x, y), names in labels.items():
            ax.annotate(', '.join(names), (x, y), xytext=(6, 4), textcoords='offset points', fontsize=9.5, color=INK)
        ax.set_xlim(left=-0.02)
        ax.set_title(f'{stream} stream', fontsize=11)
        ax.set_xlabel('regression (new misses, Group 1)')
    axes[0][0].set_ylabel('correction (fixed false alarms, Group 2)')
    save(fig, out, 'fig_tradeoff')


def figure_prediction(paths, rank, out):
    column = 'dense' if not rank else f'rank{rank}'
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
    for ax, response in zip(axes, RESPONSES):
        part = paths[(paths['response'] == response) & paths['observed'].notna()]
        values = np.concatenate([part[column].to_numpy(), part['observed'].to_numpy(), [0.0]])
        lo, hi = values.min(), values.max()
        pad = 0.08 * (hi - lo or 1.0)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=GRAY, lw=1.0, ls='--', zorder=1)
        ax.axhline(0, color=GRID, lw=1.2, zorder=1)
        ax.axvline(0, color=GRID, lw=1.2, zorder=1)
        for run, marker in RUN_MARKERS.items():
            sub = part[part['run'] == run]
            ax.scatter(sub[column], sub['observed'], marker=marker, s=46, facecolor='white' if run != 'joint' else BLUE,
                       edgecolor=BLUE, linewidth=1.4, label=run, zorder=3)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(RESPONSE_NAMES[response], fontsize=11)
        ax.set_xlabel(r'predicted change $\delta$')
    axes[0].set_ylabel('observed change (evaluator)')
    axes[1].legend(loc='lower right', handletextpad=0.3)
    save(fig, out, 'fig_prediction')


def figure_responses(premise, out):
    keys = [k for k in ('F|fill', 'F|blur', 'S|fill', 'S|blur') if k in premise['responses']]
    fig, ax = plt.subplots(figsize=(4.6, 0.55 * len(keys) + 1.2))
    for i, key in enumerate(keys):
        r = premise['responses'][key]
        for offset, name, face, colour in ((-0.13, 'target', BLUE, BLUE), (0.13, 'sham', 'white', GRAY)):
            ax.errorbar(point(r[name]), i + offset, xerr=bounds(r[name]), fmt='o', ms=7, mfc=face, mec=colour, mew=1.4, ecolor=colour,
                        elinewidth=1.2, capsize=0, label=name if i == 0 else None)
    ax.axvline(0, color=GRAY, lw=1.0)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([f'{RESPONSE_NAMES[k[0]].split(" $")[0]}, {k.split("|")[1]}' for k in keys])
    ax.set_ylim(len(keys) - 0.5, -0.5)
    ax.yaxis.grid(False)
    ax.set_xlabel('control-corrected drop $D$ (old checkpoint)')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, out, 'fig_responses')


def table_data(cases, out):
    counts = cases.groupby(['role', 'group']).size().unstack(fill_value=0).rename(columns=lambda g: f'G{g}' if g else 'unknown')
    counts['images'] = counts.sum(axis=1)
    counts['units'] = cases.groupby('role')['unit'].nunique()
    counts['positives'] = cases.groupby('role')['target'].sum().astype(int)
    counts.reset_index().to_csv(out / 'tab_data.csv', index=False)


def table_premise(premise, out):
    rows = [{'quantity': f'{RESPONSE_NAMES[k[0]].split(" $")[0]}, {k.split("|")[1]} operator', 'n_cases': r['n_cases'],
             'target': fmt(r['target']), 'sham': fmt(r['sham']), 'target_minus_sham': fmt(r['difference'])}
            for k, r in premise['responses'].items()]
    p = premise['premise']
    rows.append({'quantity': f'false-positive difference, shortcut-sensitive vs other negatives (matched on {p["matched_on"]})',
                 'n_cases': p['n_sensitive'] + p['n_insensitive'], 'target': fmt(p['fp_difference']), 'sham': '',
                 'target_minus_sham': f'shortcut {p["shortcut"]}; finding response reliable: {p["finding_reliable"]}'})
    pd.DataFrame(rows).to_csv(out / 'tab_premise.csv', index=False)


def table_memory(ws, out):
    oper = load_json(ws.validate / 'operating_range.json')
    derivative = pd.read_csv(ws.validate / 'derivative.csv')
    rows = [{'check': 'derivative', 'response': r, 'setting': f'{direction} direction', 'value': f'{part["sign_agree"].mean():.2f} sign agreement'}
            for (r, direction), part in derivative.groupby(['response', 'direction'])]
    for rank, errors in oper['compression'].items():
        for r, value in errors.items():
            rows.append({'check': 'compression', 'response': r, 'setting': f'rank {rank} ({oper["numbers_per_record"][rank]} numbers per record)',
                         'value': f'{value:.3f} relative error'})
    for r, p in oper['prediction'].items():
        rows.append({'check': 'prediction', 'response': r, 'setting': f'rank {oper["rank"] or "dense"}',
                     'value': f'{p["sign_agreement"]:.2f} sign agreement, {p["missed_harmful_changes"]} of {p["harmful_changes"]} harmful changes missed'})
    rows.append({'check': 'operating range', 'response': '', 'setting': f'rank {oper["rank"] or "dense"}, {oper["steps"]} steps, epsilon {oper["epsilon"]}',
                 'value': f'distance from w0 up to {oper["max_distance"]:.4f}'})
    pd.DataFrame(rows).to_csv(out / 'tab_memory.csv', index=False)


def table_main(results, out):
    rows, transitions = [], []
    for stream, methods in results['streams'].items():
        for method, s in methods.items():
            rows.append({'stream': stream, 'method': method, 'correction': fmt(s['correction']), 'regression': fmt(s['regression']),
                         'balanced_accuracy': fmt(s['balanced_accuracy']), 'auroc': fmt(s['auroc']), 'sensitivity': fmt(s['sensitivity']),
                         'specificity': fmt(s['specificity']), f'correction_gain_vs_{results["comparator"][stream]}': fmt(s['correction_gain']),
                         'limits_hold': s['decision']['limits_hold'], 'superior': s['decision']['superior']})
            for g in GROUPS:
                transitions.append({'stream': stream, 'method': method, 'group': f'G{g}',
                                    **{f'{a}to{b}': fmt(s[f'G{g}|{a}to{b}']) for a, b in TRANSITIONS}})
    pd.DataFrame(rows).to_csv(out / 'tab_main.csv', index=False)
    pd.DataFrame(transitions).to_csv(out / 'tab_transitions.csv', index=False)


def table_training(results, ws, out):
    frame = pd.DataFrame(results['training'])
    path = ws.metrics / 'responses.csv'
    if path.exists():
        responses = pd.read_csv(path)
        selection = pd.read_csv(ws.metrics / 'selection.csv')[['stream', 'method', 'run']]
        for r in RESPONSES:
            part = responses[responses['response'] == r].groupby('run')[['predicted', 'observed']].mean()
            part.columns = [f'predicted_{r}', f'observed_{r}']
            selection = selection.merge(part, left_on='run', right_index=True, how='left')
        frame = frame.merge(selection.drop(columns='run'), on=['stream', 'method'], how='left')
    frame.round(4).to_csv(out / 'tab_training.csv', index=False)


def stage_report(args, ws):
    out = ensure_dir(ws.report)
    results = load_json(ws.metrics / 'results.json')
    table_data(read_cases(ws), out)
    table_main(results, out)
    table_training(results, ws, out)
    with plt.rc_context(STYLE):
        figure_tradeoff(results, args, out)
        if uses_regions(args):
            premise = load_json(ws.premise / 'premise.json')
            oper = load_json(ws.validate / 'operating_range.json')
            figure_responses(premise, out)
            figure_prediction(pd.read_csv(ws.validate / 'paths.csv'), oper['rank'], out)
    if uses_regions(args):
        table_premise(premise, out)
        table_memory(ws, out)
    log(f'report: figures and tables written to {out}')
