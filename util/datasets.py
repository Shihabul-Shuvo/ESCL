import os
import re
import glob

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from tqdm import tqdm

from .utils import log, stable_hash, ensure_dir
from .masking import load_mask


CHEST_QUESTION = 'Is a pneumothorax visible on the current chest radiograph? Answer yes or no.'
EXPERIMENTS = {
    'exp1': {'question': 'Is this skin lesion a melanoma? Answer yes or no.', 'regions': True, 'match': 'ruler',
             'old_rates': (0.3, 0.03), 'new_rates': (0.0, 0.3)},
    'exp2': {'question': CHEST_QUESTION, 'regions': True, 'match': 'stratum', 'old_rates': (0.9, 0.1), 'new_rates': (0.5, 0.5)},
    'exp3': {'question': CHEST_QUESTION, 'regions': False},
}
PARTITIONS = ('old', 'memory', 'incoming', 'dev', 'test')
COLUMNS = ['role', 'case_id', 'unit', 'path', 'y', 'target', 'd', 'group', 'stratum', 'finding_mask', 'shortcut_mask', 'marker',
           'ruler', 'overlap']
MARKER_BORDER = 0.1
SMOKE_CASES = 4


def find_files(root, extensions):
    paths = {}
    if not root:
        return paths
    for dirpath, _, files in os.walk(root):
        for name in files:
            stem, ext = os.path.splitext(name)
            if ext.lower() in extensions:
                paths[stem] = os.path.join(dirpath, name)
    return paths


def assign_groups(frame):
    y, d = frame['y'], frame['d']
    frame['group'] = np.select([(y == 1) & (d == 0), (y == 0) & (d == 1), (y == 1) & (d == 1), (y == 0) & (d == 0)], [1, 2, 3, 4], 0)
    return frame


def ink_overlap(case, args):
    size = 256
    ink = ndimage.binary_dilation(load_mask(case['shortcut_mask'], size), iterations=max(1, round(args.ink_dilation * size / args.image_size)))
    lesion = load_mask(case['finding_mask'], size)
    return float((ink & lesion).sum() / max(ink.sum(), 1))


def load_isic(args):
    cohort = pd.read_csv(os.path.join(args.data_root, 'manifest', 'exp1_isic_ink_cohort.csv'), low_memory=False)
    cohort = cohort[cohort['eligible_exp1'].astype(bool)].reset_index(drop=True)
    images = find_files(args.image_root, ('.jpg', '.jpeg', '.png'))
    masks = find_files(args.mask_root, ('.png',))
    inks = {}
    for stem, path in find_files(args.ink_root, ('.png', '.jpg', '.bmp', '.tif')).items():
        match = re.search(r'ISIC_\d+', stem)
        if match:
            inks[match.group(0)] = path
    lesion = cohort['lesion_id'].fillna(cohort['archive_lesion_id'])
    unit = np.where(cohort['archive_patient_id'].notna(), 'P:' + cohort['archive_patient_id'].astype(str),
                    np.where(lesion.notna(), 'L:' + lesion.astype(str), 'I:' + cohort['isic_id']))
    frame = pd.DataFrame({
        'case_id': cohort['isic_id'], 'unit': unit, 'path': cohort['image'].map(images),
        'y': cohort['melanoma'].astype(int), 'd': cohort['ink'].astype(float), 'stratum': 'all',
        'finding_mask': cohort['best_mask_seg_filename'].str.replace(r'\.png$', '', regex=True).map(masks),
        'shortcut_mask': cohort['isic_id'].map(inks).where(cohort['ink'] == 1), 'marker': '', 'ruler': cohort['ruler'].astype(int),
    })
    log(f'ISIC 2019: {len(frame)} eligible images, {int(frame["path"].isna().sum())} without image file, '
        f'{int(frame["finding_mask"].isna().sum())} without lesion mask, '
        f'{int(((frame["d"] == 1) & frame["shortcut_mask"].isna()).sum())} ink images without ink mask')
    frame = frame[frame['path'].notna() & frame['finding_mask'].notna()].fillna({'shortcut_mask': ''}).reset_index(drop=True)
    frame['overlap'] = [ink_overlap(r, args) if r['shortcut_mask'] else 0.0 for r in frame.to_dict('records')]
    return frame


def decode_rle(codes, width, height):
    mask = np.zeros(width * height, dtype=bool)
    for code in codes:
        values = [int(v) for v in str(code).split()]
        position = 0
        for start, length in zip(values[0::2], values[1::2]):
            position += start
            mask[position:position + length] = True
            position += length
    return mask.reshape(width, height).T


def place_marker(case, args):
    grid = 64
    blocked = np.zeros((grid, grid), dtype=bool)
    if case['finding_mask']:
        coarse = np.asarray(Image.open(case['finding_mask']).convert('L').resize((grid, grid), Image.BOX)) > 0
        blocked = ndimage.binary_dilation(coarse, iterations=max(1, int(round(args.marker_margin * grid))))
    side = max(1, int(round(args.marker_size * grid)))
    lo, hi = int(MARKER_BORDER * grid), grid - int(MARKER_BORDER * grid) - side
    options = [(x, y) for y in range(lo, hi + 1) for x in range(lo, hi + 1) if not blocked[y:y + side, x:x + side].any()]
    if not options:
        return ''
    x, y = options[stable_hash(case['case_id']) % len(options)]
    return ','.join(f'{v / grid:.4f}' for v in (x, y, x + side, y + side))


def load_siim(args):
    import pydicom
    tables = [pd.read_csv(p).rename(columns=str.strip) for p in glob.glob(os.path.join(args.siim_root, '**', '*.csv'), recursive=True)]
    tables = [t for t in tables if {'ImageId', 'EncodedPixels'} <= set(t.columns)]
    if not tables:
        raise FileNotFoundError(f'No SIIM-ACR RLE CSV with ImageId and EncodedPixels under {args.siim_root}')
    rle = max(tables, key=len)
    dicoms = find_files(args.siim_root, ('.dcm',))
    out = ensure_dir(args.siim_cache)
    rows = []
    for image_id, part in tqdm(rle.groupby('ImageId'), desc='siim'):
        if image_id not in dicoms:
            continue
        image_path, mask_path = out / f'{image_id}.png', out / f'{image_id}_mask.png'
        positive = bool((part['EncodedPixels'].astype(str).str.strip() != '-1').any())
        ds = pydicom.dcmread(dicoms[image_id], stop_before_pixels=image_path.exists())
        if not image_path.exists():
            pixels = ds.pixel_array.astype(np.float32)
            if ds.get('PhotometricInterpretation') == 'MONOCHROME1':
                pixels = pixels.max() - pixels
            pixels = (pixels - pixels.min()) / max(float(pixels.max() - pixels.min()), 1e-6)
            if positive:
                mask = decode_rle(part['EncodedPixels'], int(ds.Columns), int(ds.Rows))
                Image.fromarray(mask.astype(np.uint8) * 255).resize((args.image_size,) * 2, Image.NEAREST).save(mask_path)
            Image.fromarray((pixels * 255).astype(np.uint8)).resize((args.image_size,) * 2, Image.BILINEAR).save(image_path)
        rows.append({'case_id': image_id, 'unit': 'P:' + str(ds.get('PatientID', image_id)), 'path': str(image_path), 'y': int(positive),
                     'stratum': str(ds.get('ViewPosition', 'NA')), 'finding_mask': str(mask_path) if positive else ''})
    frame = pd.DataFrame(rows).assign(d=np.nan, shortcut_mask='', marker='', ruler=0, overlap=0.0)
    frame['marker_box'] = [place_marker(r, args) for r in frame.to_dict('records')]
    log(f'SIIM-ACR: {len(rle["ImageId"].unique())} images in the mask table, {len(frame)} with a DICOM file, '
        f'{int(frame["y"].sum())} with a pneumothorax, {int((frame["marker_box"] == "").sum())} without room for the marker')
    return frame[frame['marker_box'] != ''].reset_index(drop=True)


def load_nih(args):
    meta = os.path.join(args.data_root, 'metadata')
    entry = pd.read_csv(os.path.join(meta, 'nih_chestxray14', 'Data_Entry_2017_v2020.csv'))
    google = pd.read_csv(os.path.join(meta, 'google_expert_labels', 'google2019_nih-chest-xray-labels.csv.gz'))
    neatx = pd.read_csv(os.path.join(meta, 'neatx_drain_labels', 'NIH-CX14_TubeAnnotations_NonExperts_aggregated.csv'))
    frame = entry.merge(google[['Image Index', 'Pneumothorax', 'Set Id']], on='Image Index', how='left')
    frame = frame.merge(neatx[['Image Index', 'Drain']], on='Image Index', how='left')
    stem = frame['Image Index'].str.replace(r'\.png$', '', regex=True)
    frame = pd.DataFrame({
        'case_id': stem, 'unit': 'P:' + frame['Patient ID'].astype(str), 'path': stem.map(find_files(args.image_root, ('.png',))),
        'y': frame['Pneumothorax'].map({'YES': 1, 'NO': 0}), 'target': frame['Finding Labels'].str.contains('Pneumothorax').astype(int),
        'd': frame['Drain'].astype(float), 'stratum': frame['View Position'], 'set': frame['Set Id'],
        'finding_mask': '', 'shortcut_mask': '', 'marker': '', 'ruler': 0, 'overlap': 0.0,
    })
    log(f'NIH ChestX-ray14: {int(frame["path"].notna().sum())} of {len(frame)} images found, '
        f'{int((frame["path"].notna() & frame["y"].notna()).sum())} with an expert label, '
        f'{int((frame["path"].notna() & frame["d"].notna()).sum())} with a drain label')
    return frame[frame['path'].notna()].reset_index(drop=True)


def unit_partition(frame, fractions, key, seed):
    units = frame.groupby('unit')[key].max()
    units = units.iloc[np.argsort(np.random.default_rng(seed).random(len(units)), kind='stable')]
    cuts = np.cumsum(fractions) / np.sum(fractions)
    names = pd.Series('', index=units.index, dtype=object)
    for _, members in units.groupby(units, sort=False):
        position = (np.arange(len(members)) + 0.5) / len(members)
        names[members.index] = np.array(PARTITIONS)[np.searchsorted(cuts, position)]
    return frame['unit'].map(names)


def nih_partition(frame, fractions, seed):
    flags = frame.assign(is_test=(frame['set'] == 'test') | (frame['y'].notna() & frame['d'].notna()),
                         labeled=frame['y'].notna()).groupby('unit')[['is_test', 'labeled']].any()
    u = np.random.default_rng(seed).random(len(flags))
    share = fractions[2] / (fractions[2] + fractions[3])
    names = np.where(flags['is_test'], 'test', np.where(flags['labeled'], np.where(u < share, 'incoming', 'dev'), 'old'))
    return frame['unit'].map(pd.Series(names, index=flags.index))


def max_counts(pool, rates):
    counts = []
    for y, r in zip((1, 0), rates):
        cue = int(((pool['y'] == y) & (pool['d'] == 1)).sum())
        free = int(((pool['y'] == y) & (pool['d'] == 0)).sum())
        counts.append(int(min(cue / r if r > 0 else np.inf, free / (1 - r) if r < 1 else np.inf)))
    return np.array(counts)


def cue_sample(pool, rates, counts, seed):
    parts = []
    for y, r, n in zip((1, 0), rates, counts):
        n_cue = int(round(n * r))
        for d, k in ((1, n_cue), (0, n - n_cue)):
            sub = pool[(pool['y'] == y) & (pool['d'] == d)]
            parts.append(sub.sample(n=min(k, len(sub)), random_state=seed))
    return pd.concat(parts)


def assign_marker(pool, rates, seed):
    pool = pool.copy()
    rank = pool['case_id'].map(lambda c: stable_hash(seed, c))
    pool['d'] = 0.0
    for y, r in zip((1, 0), rates):
        idx = rank[pool['y'] == y].sort_values().index
        pool.loc[idx[:int(round(len(idx) * r))], 'd'] = 1.0
    pool['marker'] = np.where(pool['d'] == 1, pool['marker_box'], '')
    return pool


def load_experiment(args):
    return {'exp1': load_isic, 'exp2': load_siim, 'exp3': load_nih}[args.experiment](args)


def build_roles(frame, args):
    cfg = EXPERIMENTS[args.experiment]
    old_rates = tuple(args.old_cue_rates or cfg.get('old_rates', (0.0, 0.0)))
    new_rates = tuple(args.new_cue_rates or cfg.get('new_rates', (0.0, 0.0)))
    if args.smoke:
        frame = frame.sample(frac=1.0, random_state=args.seed).groupby(['y', 'd'], dropna=False, sort=False).head(SMOKE_CASES)
        parts = {p: frame for p in PARTITIONS}
    else:
        if args.experiment == 'exp3':
            frame['partition'] = nih_partition(frame, args.partition_fractions, args.seed)
        else:
            frame['partition'] = unit_partition(assign_groups(frame) if args.experiment == 'exp1' else frame, args.partition_fractions,
                                                'group' if args.experiment == 'exp1' else 'y', args.seed)
        parts = {p: frame[frame['partition'] == p] for p in PARTITIONS}
    if args.experiment == 'exp1':
        roles = {'memory': parts['memory'], 'dev': parts['dev'], 'test': parts['test']}
        if args.smoke:
            roles.update(old=parts['old'], corrective=parts['incoming'], comparison=parts['incoming'])
        else:
            counts = np.minimum(max_counts(parts['incoming'], old_rates), max_counts(parts['incoming'], new_rates))
            roles.update(old=cue_sample(parts['old'], old_rates, max_counts(parts['old'], old_rates), args.seed),
                         corrective=cue_sample(parts['incoming'], new_rates, counts, args.seed),
                         comparison=cue_sample(parts['incoming'], old_rates, counts, args.seed))
    elif args.experiment == 'exp2':
        neutral = (args.eval_cue_rate, args.eval_cue_rate)
        plan = {'old': ('old', old_rates), 'memory': ('memory', neutral), 'corrective': ('incoming', new_rates),
                'comparison': ('incoming', old_rates), 'dev': ('dev', neutral), 'test': ('test', neutral)}
        roles = {role: assign_marker(parts[source], rates, args.seed) for role, (source, rates) in plan.items()}
    else:
        known = {p: part[part['y'].notna()] for p, part in parts.items()}
        roles = {'old': parts['old'].assign(y=parts['old']['target']), 'corrective': known['incoming'].assign(target=known['incoming']['y']),
                 'comparison': known['incoming'], 'dev': known['dev'], 'test': known['test']}
    out = pd.concat([part.assign(role=role) for role, part in roles.items()], ignore_index=True)
    if args.experiment != 'exp3':
        out['target'] = out['y']
    return assign_groups(out)[COLUMNS]
