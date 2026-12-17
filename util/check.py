import os
import shutil
import time
from argparse import Namespace
from importlib import metadata
from pathlib import Path

import numpy as np
import torch

from .utils import log, save_json, load_json, read_jsonl
from .datasets import load_experiment, build_roles
from .memory import RESPONSES, Evidence, response_rows
from .train import METHODS
from .engine import STREAMS, Workspace, get_model, load_state, read_cases, role, score, uses_regions, active_methods


FOLDERS = {'exp1': ('data_root', 'image_root', 'mask_root', 'ink_root'), 'exp2': ('siim_root',), 'exp3': ('data_root', 'image_root')}
MIN_GPU_GB, MIN_DISK_GB = 24, 30


def check_packages():
    missing, different = [], []
    for spec in (Path(__file__).resolve().parents[1] / 'requirements.txt').read_text().split():
        name, _, pinned = spec.partition('==')
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            missing.append(name)
            continue
        if pinned and installed.split('+')[0] != pinned:
            different.append(f'{name} {installed} (pinned {pinned})')
    if missing:
        return 'FAIL', 'not installed: ' + ', '.join(missing)
    return ('WARN', 'versions differ: ' + ', '.join(different)) if different else ('OK', 'pinned versions installed')


def check_device(args):
    if not args.device.startswith('cuda'):
        return 'WARN', f'running on {args.device}; the full run expects a GPU'
    if not torch.cuda.is_available():
        return 'FAIL', ('PyTorch cannot see a CUDA GPU; run on a GPU node, and if nvidia-smi works there, install the torch '
                        'build that matches its CUDA driver from pytorch.org')
    props = torch.cuda.get_device_properties(0)
    if args.dtype == 'bfloat16' and not torch.cuda.is_bf16_supported():
        return 'FAIL', (f'{props.name} has no bfloat16 support; use an A100, H100, L40S, A6000 or RTX 3090 or newer, '
                        'or add --dtype float32 if the GPU has about twice the memory (float16 can overflow in Gemma 3)')
    gb = props.total_memory / 2 ** 30
    return ('OK' if gb >= MIN_GPU_GB else 'WARN'), f'{props.name}, {gb:.0f} GB (about {MIN_GPU_GB} GB expected)'


def check_model(args):
    from transformers import AutoConfig
    try:
        AutoConfig.from_pretrained(args.model)
    except Exception as error:
        return 'FAIL', (f'{args.model} cannot be loaded ({type(error).__name__}); accept its terms on Hugging Face and run '
                        '`hf auth login`; if the GPU nodes have no internet, download the model on a login node first')
    return 'OK', args.model


def check_disk(args):
    gb = shutil.disk_usage(args.output_dir).free / 2 ** 30
    return ('OK' if gb >= MIN_DISK_GB else 'WARN'), f'{gb:.0f} GB free (about {MIN_DISK_GB} GB expected)'


def check_data(args, smoke):
    missing = [f'--{k.replace("_", "-")}' for k in FOLDERS[args.experiment] if not os.path.isdir(getattr(args, k))]
    if missing:
        return [('data', 'FAIL', 'folder not found for ' + ', '.join(missing))], None
    try:
        frame = load_experiment(args)
        cases = build_roles(frame.copy(), args)
    except Exception as error:
        return [('data', 'FAIL', f'{type(error).__name__}: {error}')], None
    table = cases.groupby(['role', 'group']).size().unstack(fill_value=0)
    log(f'check: images per role and group (group 0: shortcut status unknown)\n{table}')
    needed = ['old', 'corrective', 'comparison', 'dev', 'test'] + (['memory'] if uses_regions(args) else [])
    empty = [r for r in needed if r not in table.index] + [f'{r} group {g}' for r in ('dev', 'test') for g in (1, 2)
                                                           if table.get(g, {}).get(r, 0) == 0]
    rows = [('data', 'FAIL' if empty else 'OK', 'empty: ' + ', '.join(empty) if empty else f'{len(cases)} images in {len(table)} roles')]
    plan = {'images': cases['role'].value_counts().to_dict(), 'regions': {}}
    if uses_regions(args):
        coverage = {}
        for kind in RESPONSES:
            evidence = Evidence(role(cases, 'memory'), kind, args)
            total = len(evidence.cases) + evidence.n_skipped
            coverage[kind] = len(evidence.cases) / total if total else 0.0
            rows.append((f'{kind} response', 'OK' if evidence.cases else 'WARN',
                         f'{len(evidence.cases)} of {total} memory cases have {args.k_controls + 1} matched regions'))
        if not any(coverage.values()):
            rows.append(('memory', 'FAIL', 'no memory case has matched regions for either response'))
        plan['regions'] = {r: sum(len(response_rows(role(cases, r), k, args)) * coverage[k] for k in RESPONSES) for r in ('memory', 'dev', 'test')}
    build_roles(frame.copy(), smoke).to_csv(Workspace(smoke.output_dir).cases, index=False)
    return rows, plan


def smoke_args(args):
    return Namespace(**{**vars(args), 'smoke': True, 'overwrite': True, 'output_dir': str(Path(args.output_dir) / 'check'),
                        'old_steps': 3, 'steps': 3, 'lambdas': [args.lambdas[len(args.lambdas) // 2]],
                        'fd_steps': [args.fd_steps[len(args.fd_steps) // 2]], 'fd_cases': 1, 'checkpoints': [0.5, 1.0], 'n_boot': 50})


def check_setup(args):
    smoke = smoke_args(args)
    Workspace(smoke.output_dir)
    rows = [('packages', *check_packages()), ('device', *check_device(args)), ('model', *check_model(args)), ('disk', *check_disk(args))]
    data_rows, plan = check_data(args, smoke)
    rows += data_rows
    for item, status, detail in rows:
        log(f'check: {status:4s} {item}: {detail}')
    save_json({'checks': [dict(zip(('item', 'status', 'detail'), r)) for r in rows], 'plan': plan}, Path(smoke.output_dir) / 'check.json')
    failed = [r[0] for r in rows if r[1] == 'FAIL']
    if failed:
        log(f'check: {args.experiment} is not ready; fix {", ".join(failed)} and run the check again')
        raise SystemExit(1)
    log(f'check: setup ready; running every stage on a few cases with {args.model} and the full settings')
    return smoke, plan


def check_estimate(args, smoke, ws, plan):
    model = get_model(smoke)
    model.set_state(load_state(ws.old))
    dev = role(read_cases(ws), 'dev')
    start = time.time()
    score(model, dev, smoke)
    per_image = (time.time() - start) / max(len(dev), 1)
    measured = {r['method']: r['seconds_per_step'] for r in read_jsonl(ws.update / 'runs.jsonl') if r['stream'] == 'corrective'}
    methods = [m for m in active_methods(args) if m not in ('frozen', 'threshold')]
    default = float(np.mean(list(measured.values()))) if measured else 0.0
    step = {m: measured.get(m, default) for m in set(methods) | {'ordinary', 'symmetric', 'joint'}}
    runs = {m: len(args.lambdas) if METHODS[m].get('lam') else 1 for m in methods}
    selected = len(STREAMS) * len(methods) + 1
    n = plan['images']
    training = args.old_steps * step['ordinary'] + len(STREAMS) * args.steps * sum(k * step[m] for m, k in runs.items())
    passes = (len(STREAMS) * sum(runs.values()) + 1) * n.get('dev', 0) + selected * n.get('test', 0) + n.get('corrective', 0) + n.get('comparison', 0)
    if uses_regions(args):
        r = plan['regions']
        training += args.steps * sum(step[m] for m in ('ordinary', 'symmetric', 'joint'))
        passes += (args.k_controls + 2) * ((3 + 3 * len(args.checkpoints)) * r['dev'] + 3 * r['memory'] + (selected + 1) * r['test'])
    hours = {'training': training / 3600, 'scoring': passes * per_image / 3600}
    hours['total'] = hours['training'] + hours['scoring']
    out = Path(smoke.output_dir) / 'check.json'
    save_json({**load_json(out), 'seconds_per_step': measured, 'seconds_per_image': per_image, 'estimated_hours': hours}, out)
    log(f'check: {args.experiment} is ready. Estimated full run on this machine: about {hours["total"]:.1f} h '
        f'({hours["training"]:.1f} h training, {hours["scoring"]:.1f} h scoring and region measurements). '
        f'The check outputs in {smoke.output_dir} are for testing only.')
