import os
import argparse
import datetime
import time
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent
os.environ.setdefault('HF_TOKEN_PATH', os.path.join(os.environ.get(
    'HF_HOME', os.path.join(os.environ.get('XDG_CACHE_HOME', os.path.join(os.path.expanduser('~'), '.cache')), 'huggingface')), 'token'))
for _key, _sub in (('HF_HOME', 'hf'), ('TORCH_HOME', 'torch'), ('XDG_CACHE_HOME', 'xdg'), ('MPLCONFIGDIR', 'mpl')):
    os.environ.setdefault(_key, str(CODE_ROOT / '.cache' / _sub))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import torch

from util import *


STAGES = ['split', 'old', 'premise', 'memory', 'validate', 'update', 'evaluate', 'report']


def get_args_parser():
    parser = argparse.ArgumentParser(
        'When does retention prevent correction? Evidence-selective updates for medical VLMs', add_help=False)
    parser.add_argument('--stage', default='all', choices=['all', 'check'] + STAGES,
                        help='pipeline stage to run (default: all, in order); check tests the setup and runs every stage on a few cases')
    parser.add_argument('--experiment', default='exp1', choices=list(EXPERIMENTS),
                        help='exp1 ISIC ink, exp2 SIIM-ACR synthetic marker, exp3 NIH drain (H1 only)')
    parser.add_argument('--data-root', default=str(CODE_ROOT / 'data'), type=str,
                        help='folder with metadata/ and manifest/ of the public annotations')
    parser.add_argument('--image-root', default='', type=str, help='ISIC 2019 training images (exp1) or NIH ChestX-ray14 images (exp3)')
    parser.add_argument('--mask-root', default='', type=str, help='IMA++ lesion masks (exp1)')
    parser.add_argument('--ink-root', default='', type=str, help='Missouri S&T ISIC 2019 ink-mark masks (exp1)')
    parser.add_argument('--siim-root', default='', type=str, help='SIIM-ACR training DICOM files and RLE mask CSV (exp2)')
    parser.add_argument('--siim-cache', default=str(CODE_ROOT / 'results' / 'siim_png'), type=str,
                        help='where SIIM-ACR DICOM files are converted once to PNG')
    parser.add_argument('--output_dir', default='', type=str, help='default: results/<experiment>')
    parser.add_argument('--smoke', action='store_true',
                        help='executability check: every role uses the same few cases per label and shortcut status')
    parser.add_argument('--device', default='cuda', help='device to use')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--overwrite', action='store_true', help='recompute cached outputs of the selected stages')

    parser.add_argument('--partition-fractions', default=[0.40, 0.10, 0.25, 0.10, 0.15], type=float, nargs=5,
                        help='unit-level fractions for old training, memory estimation, incoming training, development and test')
    parser.add_argument('--old-cue-rates', default=None, type=float, nargs=2, metavar=('POS', 'NEG'),
                        help='shortcut-cue rate among positives and negatives of the old stream (exp1 0.3 0.03, exp2 0.9 0.1)')
    parser.add_argument('--new-cue-rates', default=None, type=float, nargs=2, metavar=('POS', 'NEG'),
                        help='shortcut-cue rate among positives and negatives of the corrective stream (exp1 0.0 0.3, exp2 0.5 0.5)')
    parser.add_argument('--eval-cue-rate', default=0.5, type=float,
                        help='marker rate of memory-estimation, development and test images in exp2, independent of the label')
    parser.add_argument('--marker-size', default=0.06, type=float, help='side of the square synthetic marker as a fraction of the image side')
    parser.add_argument('--marker-intensity', default=1.0, type=float, help='marker intensity (0-1)')
    parser.add_argument('--marker-margin', default=0.05, type=float, help='dilation of the pneumothorax mask that the marker avoids')
    parser.add_argument('--max-overlap', default=0.1, type=float,
                        help='share of the shortcut region inside the finding region above which a case is excluded from responses')

    parser.add_argument('--model', default='google/medgemma-4b-it', type=str, help='frozen medical VLM backbone')
    parser.add_argument('--dtype', default='bfloat16', choices=['bfloat16', 'float16', 'float32'])
    parser.add_argument('--image-size', default=896, type=int, help='fixed square working resolution of images and masks')
    parser.add_argument('--processor-kwargs', default='{}', type=str, help='JSON keyword arguments passed to every processor call')
    parser.add_argument('--grad-checkpointing', action='store_true')
    parser.add_argument('--lora-rank', default=8, type=int)
    parser.add_argument('--lora-alpha', default=16, type=int)
    parser.add_argument('--lora-targets', default=r'.*(language_model|text_model).*\.(q_proj|v_proj)$', type=str,
                        help='query and value projections of the language model')

    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--batch-size', default=16, type=int, help='images per optimization step')
    parser.add_argument('--micro-batch', default=4, type=int, help='images per forward pass')
    parser.add_argument('--old-steps', default=1000, type=int, help='Stage 0 training steps')
    parser.add_argument('--steps', default=300, type=int, help='update budget in steps, identical for every method')
    parser.add_argument('--region-batch', default=2, type=int, help='region cases per step for the region-based comparators')

    parser.add_argument('--k-controls', default=3, type=int, help='matched control regions K per target')
    parser.add_argument('--ring', default=12, type=int, help='width of the background ring around a masked region (px)')
    parser.add_argument('--feather', default=3.0, type=float, help='edge blending of the masking operators (px)')
    parser.add_argument('--blur-sigma', default=12.0, type=float, help='sigma of the local-blur operator (px)')
    parser.add_argument('--ink-dilation', default=3, type=int, help='dilation of thin ink targets (px)')
    parser.add_argument('--border', default=8, type=int, help='distance of control regions from targets, annotations and image borders (px)')

    parser.add_argument('--ranks', default=[1, 2, 4], type=int, nargs='+', help='truncated SVD ranks compared with the dense memory')
    parser.add_argument('--memory-rank', default=0, type=int, help='rank of the main runs; 0 uses the rank selected by the compression check')
    parser.add_argument('--rank-tolerance', default=0.1, type=float, help='accuracy target of the compression check (relative error)')
    parser.add_argument('--fd-steps', default=[0.01, 0.03, 0.1], type=float, nargs='+', help='finite-difference step sizes')
    parser.add_argument('--fd-cases', default=16, type=int, help='memory-estimation cases per stratum for the derivative check')
    parser.add_argument('--checkpoints', default=[0.33, 0.67, 1.0], type=float, nargs='+',
                        help='early, middle and final checkpoints of the development updates')
    parser.add_argument('--epsilon', default=0.2, type=float, help='tolerance in the harmful direction, in units of the scale s')
    parser.add_argument('--lambdas', default=[0.1, 1.0, 10.0], type=float, nargs='+', help='penalty weights tried on development data')
    parser.add_argument('--methods', default=list(METHODS), nargs='+', choices=list(METHODS))
    parser.add_argument('--comparator', default='finding', choices=list(METHODS), help='main comparator of the decision rule')
    parser.add_argument('--premise-min', default=10, type=int, help='cases per arm below which a premise check is inconclusive')

    parser.add_argument('--regression-limit', default=0.10, type=float, help='absolute regression limit')
    parser.add_argument('--regression-margin', default=0.05, type=float, help='regression limit relative to the comparator')
    parser.add_argument('--ba-margin', default=0.03, type=float, help='non-inferiority margin for incoming balanced accuracy')
    parser.add_argument('--n-boot', default=1000, type=int, help='paired bootstrap resamples of independence units')
    parser.add_argument('--ci', default=95.0, type=float, help='bootstrap interval level')
    return parser


def main(args):
    print(args)
    torch.manual_seed(args.seed)
    runners = {
        'split': stage_split, 'old': stage_old, 'premise': stage_premise, 'memory': stage_memory,
        'validate': stage_validate, 'update': stage_update, 'evaluate': stage_evaluate, 'report': stage_report,
    }
    stages = STAGES if args.stage == 'all' else [args.stage]
    if args.stage == 'check':
        full = args
        args, plan = check_setup(full)
        stages = STAGES[1:]
    ws = Workspace(args.output_dir)
    start_time = time.time()
    for stage in stages:
        stage_start = time.time()
        utils.log(f'stage {stage}: start')
        runners[stage](args, ws)
        utils.log(f'stage {stage}: done in {datetime.timedelta(seconds=int(time.time() - stage_start))}')
    if args.stage == 'check':
        check_estimate(full, args, ws, plan)
    total_time_str = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    print('Total time {}'.format(total_time_str))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        'When does retention prevent correction? Evidence-selective updates for medical VLMs', parents=[get_args_parser()])
    args = parser.parse_args()
    if not args.output_dir:
        args.output_dir = str(CODE_ROOT / 'results' / args.experiment)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
